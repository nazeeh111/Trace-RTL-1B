"""Read a partial two-output truth table as a signed bipartite graph.

Messages alternate between rows and currently available wires. A proposed
instruction is embedded by reading out the updated rows with its own truth
vector. The policy also sees exact joint last-use feasibility. An optional
conditioner consumes the released sparse model's signed gate logits.
"""
from lesson import (Path,check,sha,raw,np,torch,Problem,Counter,tensor,program,build,
                   code as lessons)
from retirement import (WIDTH,AUX,store,read,quantized,dynamic,replace,moves,nn,F,lru_cache)
import math


def code():return sha(Path(__file__).read_bytes()+lessons().encode())


@lru_cache(None)
@torch.inference_mode(False)
def pairs(n):
    a,b,k=torch.tensor(moves(n)).T
    return a,b,k


def unpack(values):
    v=np.array(values,dtype='<u8')
    return torch.from_numpy(np.unpackbits(v.view(np.uint8),axis=-1,bitorder='little')
                                .reshape(*v.shape,64)).float()


def input_table(batch,axes):
    n=len(batch[0][0])
    check(all(p.mask.bit_length()<=64 and len(x)==n for x,p in batch),'table bounds')
    table=unpack([(*p.allowed,*data,p.mask,*x) for (x,p),data in zip(batch,axes,strict=True)])
    mask=table[:,6:7]
    rows=table[:,:7].transpose(1,2).contiguous()
    signs=2*table[:,7:]-mask
    a,b,k=pairs(n)
    ga=table[:,7+a]
    gb=table[:,7+b]
    candidate=torch.where((k==4)[None,:,None],(ga-gb).abs(),
            (ga-(k&1).float()[None,:,None]).abs()*(gb-((k>>1)&1).float()[None,:,None]).abs())
    return rows,signs,(2*candidate-1)*mask


class Round(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.to_wire=nn.Sequential(nn.Linear(h,h),nn.LayerNorm(h),nn.SiLU())
        self.to_row=nn.Sequential(nn.Linear(2*h,h),nn.LayerNorm(h),nn.SiLU())

    def forward(self,signs,rows,scale,valid):
        wire=self.to_wire(torch.bmm(signs,rows)*scale)
        table=torch.bmm(signs.transpose(1,2),wire)/math.sqrt(signs.shape[1])
        rows=rows+self.to_row(torch.cat((table,rows),2))*valid
        return rows,wire


class Policy(nn.Module):
    def __init__(self,width=56,rank=24,rounds=2,row=True,prior=True,local=True):
        super().__init__()
        self.cfg=dict(width=width,rank=rank,rounds=rounds,row=row,prior=prior,local=local)
        check(8<=width<=256 and 8<=rank<=128 and 1<=rounds<=5,'shape')
        self.inp=nn.Sequential(nn.Linear(7,rank),nn.SiLU())
        self.stages=nn.ModuleList(Round(rank) for _ in range(rounds))
        self.project=nn.Linear(rank,width)
        self.ends=nn.Linear(rank,width,bias=False)
        self.act=nn.Sequential(nn.Linear(WIDTH+2,width),nn.SiLU(),nn.Linear(width,width))
        self.state=nn.Linear(AUX,width)
        self.hidden=nn.Sequential(nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.left=nn.Linear(width,width,bias=False)
        self.world=nn.Linear(width,width,bias=False)
        self.tail=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.hold=nn.Linear(AUX,width//2)
        self.use=nn.Linear(width,width//2)
        self.survive=nn.Linear(rank,width//2,bias=False)
        self.output=nn.Linear(width//2,1)
        self.budget=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),nn.Linear(width,2))
        self.strength=nn.Parameter(torch.tensor(.45))
        self.register_buffer('mu',torch.zeros(WIDTH))
        self.register_buffer('sd',torch.ones(WIDTH))

    def forward(self,x,r,table,prior):
        rows,signs,fresh=table
        n=signs.shape[1]
        i,j,k=pairs(n)
        b,u,_=x.shape
        v=rows[:,:,6:]
        scale=v.sum(1,keepdim=True).rsqrt()
        # Include parity as an operator feature even without local statistics.
        y=((x-self.mu)/self.sd).clamp(-6,6) if self.cfg['local'] else torch.zeros_like(x)
        z=prior if self.cfg['prior'] else torch.zeros_like(prior)
        code=(k==4).float()[None,:,None].expand(b,-1,-1)
        gate=self.act(torch.cat((y,code,z.clamp(-16,0).unsqueeze(-1)/4),2))
        joint=r if self.cfg['local'] else r[:,:,:,:1].expand_as(r)
        gate=gate+self.state(joint[:,:,0])
        if self.cfg['row']:
            h=self.inp(rows)*v
            for layer in self.stages:h,w=layer(signs,h,scale,v)
            word=self.ends(w)
            gate=gate+self.project(torch.bmm(fresh,h)*scale)+.5*(word[:,i]+word[:,j])
        g=self.hidden(gate)
        local=g.reshape(b,u//5,5,-1).amax(2)
        context=local.amax(1,keepdim=True)
        g=g+self.left(local).repeat_interleave(5,dim=1)+self.world(context)
        score=self.tail(g).squeeze(-1)+self.strength*z
        retained=self.use(g)[:,:,None]+self.hold(joint)
        if self.cfg['row']:
            msg=self.survive(w)
            a,c=msg[:,i],msg[:,j]
            retained=retained+torch.stack((torch.zeros_like(a),a,c,a+c),2)
        use=self.output(F.silu(retained)).squeeze(-1)
        worth=self.budget(torch.cat((g.mean(1),g.amax(1)),1))
        return score,use,worth


def save(path,net,meta,int8=False):
    params={k:t.detach().cpu().contiguous() for k,t in net.state_dict().items()}
    if int8:
        for key,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q,s=quantized(params.pop(key+'.weight'))
                params[key+'.int8']=q
                params[key+'.scale']=s
    return store(path,params,dict(kind='incidence',version=code(),cfg=net.cfg,
                      precision='int8' if int8 else 'float32',meta=meta))


def restore(path):
    info,state=read(path)
    check(info['kind']=='incidence' and info['version']==code(),'weight provenance')
    net=Policy(**info['cfg'])
    check(bool((state['sd']>0).all()) and all(torch.isfinite(v).all() for v in state.values()),'weights')
    updates={}
    if info['precision']=='int8':
        for k,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q=state.pop(k+'.int8')
                s=state.pop(k+'.scale')
                state[k+'.weight']=q.float()*s[:,None]
                updates[k]=dynamic(q,s,state.get(k+'.bias'))
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,m in updates.items():replace(net,k,m)
    return net.eval(),info


class Advisor:
    def __init__(self,net,base=None):
        self.model=base.model if base else None
        self.parent=base
        self.head=net
        self.stats=Counter()
        check(bool(base)==net.cfg['prior'],'incompatible prior')

    @torch.inference_mode()
    def score(self,batch):
        n=len(batch[0][0])
        x,r=tensor(batch)
        a=input_table(batch,[p.inputs[:2] for _,p in batch])
        if self.parent:
            z=self.model.predict(batch)
            prior=torch.from_numpy(z[:,[5*(i*n+j)+k for i,j,k in moves(n)]]).clamp(-60,0)
        else:prior=torch.zeros(x.shape[:2])
        score,h,worth=self.head(x,r,a,prior)
        legal=r[:,:,:,0].bool()
        self.stats.update(batches=1,frontiers=len(batch))
        use=h.masked_fill(~legal,-1.e4).log_softmax(2)
        check(torch.isfinite(score).all() and torch.isfinite(use).all(),'infinite prediction')
        return score.numpy(),use.numpy(),legal.numpy()

