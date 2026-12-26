"""Learn the implementation cost of a full control decomposition.

The attention bias is learned from each stage's share of the symbolic
cost. The chain model passes messages from the future and the past of a
program. Each prediction uses only this program and its input matrix.
"""
from sequence_data import revision,states,Path,check,sha,np,path,graph_profile
from routing import verify,emit
from chooser import torch,nn,F,FORGE,store,read,file_sha,quantized,dynamic,replace

KIND='routing-trajectory-model-v1'
WIDTH=64
LEVELS=9


def code():
    return sha(Path(__file__).read_bytes()+revision().encode()+(FORGE/'recover/package.py').read_bytes())


class Exchange(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.mix=nn.Sequential(nn.Linear(h*4,h),nn.SiLU(),nn.Linear(h,h))
        self.balance=nn.LayerNorm(h)

    def forward(self,x,mask):
        zero=x[:,:1]*0.
        left=torch.cat([zero,x[:,:-1]],dim=1)
        right=torch.cat([x[:,1:],zero],dim=1)
        totals=x.sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)
        msg=self.mix(torch.cat((x,left,right,totals.expand_as(x)),dim=-1))
        return self.balance(x+msg)*mask


class Simulator(nn.Module):
    def __init__(self,width=64,rounds=2,structure=False,analytic=True):
        super().__init__()
        check(8<=width<=256 and 0<=rounds<=6,'dimensions')
        self.cfg=dict(width=width,rounds=rounds,structure=structure,analytic=analytic)
        h=width
        self.project=nn.Sequential(nn.Linear(WIDTH+4,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h))
        self.messages=nn.ModuleList(Exchange(h) for _ in range(rounds))
        self.local=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,2))
        self.global_state=nn.Sequential(nn.Linear(h*3+(6 if structure else 0),h),nn.SiLU(),nn.Linear(h,2))

    def forward(self,events,pattern=None):
        mask=(events[:,:,56:57]>0).to(events.dtype)
        fees=events[:,:,:4]
        total=fees[:,:,:1].sum(1,keepdim=True)
        scale=total.clamp_min(1)
        ratio=fees/scale
        if self.cfg['analytic']:
            x=torch.cat((torch.log1p(fees)/10,ratio,events[:,:,4:]),dim=-1)
        else:
            x=torch.cat((torch.zeros_like(fees),torch.zeros_like(fees),events[:,:,4:]),dim=-1)
        h=self.project(x)*mask
        for step in self.messages:h=step(h,mask)
        local=self.local(h)
        weight=local[:,:,:1].masked_fill(mask==0,-1e6).softmax(1)
        pooled=[(h*weight).sum(1),h.sum(1)/mask.sum(1).clamp_min(1),
                h.masked_fill(mask==0,-1e6).amax(1)]
        if self.cfg['structure']:pooled.append(pattern)
        residual,delay=self.global_state(torch.cat(pooled,dim=-1)).unbind(-1)
        if self.cfg['analytic']:
            adjusted=(fees[:,:,0]*torch.exp(local[:,:,1].clamp(-4,4))*.266).sum(-1)
            area=torch.log1p(adjusted)+residual*.5
        else:area=residual+4
        return area,2.-F.softplus(delay)


def save(net,dest,training,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(dest,state,dict(kind=KIND,structure=code(),training=training,config=net.cfg,
                                 precision='int8' if int8 else 'float32'))


def restore(file):
    info,state=read(file)
    check(info['kind']==KIND and info['structure']==code(),'wrong scoring network')
    net=Simulator(**info['config'])
    check(all(torch.isfinite(a).all() for a in state.values()),'invalid weights')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in edits.items():replace(net,k,v)
    return net.eval(),info


def risk(area,slack,margin=.15):
    """Smooth penalty to avoid predicted late arrivals."""
    return area+F.softplus((margin-slack)*12)*.4


def array(xs):
    target=np.zeros((len(xs),LEVELS,WIDTH),np.float32)
    for i,row in enumerate(xs):
        check(0<len(row)<=LEVELS,'program depth')
        target[i,:len(row)]=row
    return target


@torch.no_grad()
def predict(net,events,profiles=None):
    x=torch.from_numpy(array(events))
    y=None if profiles is None else torch.as_tensor(np.asarray(profiles,np.float32))
    if net is None:
        return torch.log1p(.266*x[:,:,0].sum(1)),torch.full((len(x),),1.)
    a,s=net(x,y)
    check(torch.isfinite(a).all() and torch.isfinite(s).all(),'invalid estimates')
    return a,s


def forecast(net,t,plans,margin=.15):
    rows=[path(t,p) for p in plans]
    graphs=None
    if net is not None and net.cfg['structure']:
        graphs=[graph_profile(verify(t,emit(t,p))) for p in plans]
    a,s=predict(net,rows,graphs)
    return risk(a,s,margin).tolist()
