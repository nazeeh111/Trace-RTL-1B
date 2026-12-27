"""Predict truth functions for the intermediate wires on a residual chain.

All mask decisions are made before any synthesis query. Messages cross
transition boundaries in both directions and also propagate the demand
to distinguish individual pairs of reachable residual histories. The
network sees neither numerical state labels nor the teacher's code sets.
"""
from pullback import (NODE,EDGE,raw,Path,sha,ints,np,math,require,represent,code as graphs)
from coordinates import coding,belongs,possibilities
from oracle import separates,pairs
from negotiation import torch,nn,F,long,add,softmax,read,store,quantized,dynamic,replace
from partition import ROOT


def code():
    return sha(Path(__file__).read_bytes()+graphs().encode()+(ROOT/'recover/package.py').read_bytes()+
            (Path(__file__).parents[1]/'cascade/negotiation.py').read_bytes())


def collect(rows,key):return np.concatenate([r[key] for r in rows])


def offsets(n):return n.cumsum()-n


def index(rows,name,size):
    return long(np.concatenate([r[name]+a for r,a in zip(rows,offsets(size),strict=True)]))


class Inputs:
    def __init__(self,rows):
        self.x=torch.from_numpy(collect(rows,'x'))
        self.edges=torch.from_numpy(collect(rows,'edge'))
        self.sizes=np.array([len(r['x']) for r in rows])
        self.n=len(self.x)
        pairs=np.array([int(r['pair'].max())+1 if len(r['pair']) else 0 for r in rows])
        self.npairs=int(pairs.sum())
        self.send=index(rows,'send',self.sizes)
        self.receive=index(rows,'receive',self.sizes)
        self.cover=index(rows,'coordinate',self.sizes)
        self.obligation=index(rows,'pair',pairs)
        self.incoming=torch.bincount(self.receive,minlength=self.n).float()
        self.inputs=torch.bincount(self.send,minlength=self.n).float()
        self.amount=torch.bincount(self.cover,minlength=self.n).float().clamp_min(1.)
        m=self.x[:,2]*8.
        self.fixed=(self.x[:,0]>0)|(m<=2.)
        pool=(torch.pow(2.,m-1)-1.).clamp_min(1.)
        freq=((m.log2()+.3)/pool).clamp(.001,.95)
        self.prior=torch.where(self.fixed,6.,torch.logit(freq))
        self.context=torch.stack([self.incoming.log1p()/5.,self.inputs/4.,self.prior/5.,
                                   self.amount.log1p()/3.],1)

    def deficits(self,z):
        # Product of probabilities that no predicted bit separates a
        # specific pair. This is an inductive bias, not a proof of legality.
        mass=F.logsigmoid(-z)[self.cover]
        uncovered=torch.exp(add(mass,self.obligation,self.npairs))
        aggregate=add(uncovered[self.obligation],self.cover,self.n)
        return aggregate/self.amount,uncovered


class Step(nn.Module):
    def __init__(self,h):
        super().__init__()
        d=h//2
        self.emit=nn.Linear(h,1)
        self.reduce=nn.Linear(h,d)
        self.gates=nn.Linear(EDGE,d)
        self.mixer=nn.Sequential(nn.Linear(h+3*d+5,h),nn.SiLU(),nn.Linear(h,h))
        self.norm=nn.LayerNorm(h)

    def forward(self,h,data,mode):
        z=self.emit(h).flatten()+data.prior
        p=torch.where(data.fixed,torch.ones_like(z),z.sigmoid())
        deficits,_=data.deficits(z)
        short=self.reduce(h)
        gain=self.gates(data.edges).sigmoid()
        mass=p[data.send]
        total=add(mass,data.receive,data.n)
        later=add(short[data.send]*gain*mass[:,None],data.receive,data.n)/(1.+total[:,None])
        earlier=add(short[data.receive]*gain,data.send,data.n)/data.inputs.clamp_min(1.)[:,None]
        # Distinguish two bits which are good in isolation but cover
        # precisely the same combinations of histories.
        used=p[data.cover]
        paired=add(short[data.cover]*used[:,None],data.obligation,data.npairs)
        matches=add(used,data.obligation,data.npairs)
        average=paired/(1.+matches[:,None])
        similar=add(average[data.obligation],data.cover,data.n)/data.amount[:,None]
        pressure=add(matches[data.obligation],data.cover,data.n)/data.amount
        meta=torch.stack([p,deficits,total.log1p()/3.,pressure/4.,data.fixed.float()],1)
        if mode=='local':
            later=later*0.;earlier=earlier*0.;similar=similar*0.;meta=meta*0.
        if mode=='forward':later=later*0.;meta=meta.clone();meta[:,2]=0.
        if mode=='uncoupled':similar=similar*0.;meta=meta.clone();meta[:,[1,3]]=0.
        context=torch.cat([h,later,earlier,similar,meta],1)
        return self.norm(h+self.mixer(context)),z


class Encoder(nn.Module):
    def __init__(self,width=32,depth=2,mode='full'):
        super().__init__()
        require(8<=width<=192 and 1<=depth<=8 and mode in ('full','forward','local','uncoupled'),
                'architecture')
        self.config=dict(width=width,depth=depth,mode=mode)
        self.lift=nn.Sequential(nn.Linear(NODE+4,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.blocks=nn.ModuleList(Step(width) for _ in range(depth))
        self.finish=nn.Linear(width,1)
        self.mode=mode

    def forward(self,data):
        context=data.context
        if self.mode in ('local','forward'):
            context=context.clone()
            context[:,0]=0.
        h=self.lift(torch.cat([data.x,context],1))
        history=[]
        for layer in self.blocks:
            h,z=layer(h,data,self.mode)
            history.append(z)
        return history+[self.finish(h).flatten()+data.prior]


def produce(m,z,offset=0.):
    if m<=2:return coding(m,'binary')
    masks=possibilities(m)
    require(len(masks)==len(z) and np.isfinite(z).all(),'decoder position')
    order=np.argsort(-z,kind='stable')
    # Enforce injection by maintaining the pairs still aliased by the
    # generated signals. Include confident redundant bits up to a cap.
    need=(1<<len(pairs(m)))-1
    chosen=[]
    for j in order:
        mask=masks[j]
        if z[j]<=offset or len(chosen)>=m:break
        chosen.append(mask)
        need&=~separates(m,mask)
    for j in order:
        if not need:break
        mask=masks[j]
        cover=separates(m,mask)
        if need&cover:
            chosen.append(mask)
            need&=~cover
    result=tuple(sorted(chosen))
    require(not need and belongs(m,result),'unseparated residuals')
    return result


def emit(rec,values,offset=0.):
    require(len(values)==len(rec['x']),'signal count')
    codes=[]
    for m,j in zip(rec['state'],rec['positions'],strict=True):
        m=int(m)
        z=values[j:j+len(possibilities(m))]
        codes.append(produce(m,z,offset))
    return codes


def infer(net,chain,offset=0.):
    rec=represent(chain)
    with torch.no_grad():value=net(Inputs([rec]))[-1].numpy()
    return emit(rec,value,offset),value


def publish(net,path,meta,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='state-functions',version=code(),config=net.config,
                                precision='int8' if q8 else 'float32',meta=meta))


def restore(path):
    h,w=read(path)
    require(h['kind']=='state-functions' and h['version']==code(),'checkpoint type')
    net=Encoder(**h['config'])
    changed={}
    if h['precision']=='int8':
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                changed[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(h['precision']=='float32','checkpoint precision')
    net.load_state_dict(w)
    for k,op in changed.items():replace(net,k,op)
    return net.eval(),h

