"""Predict the signed effect of a reversible basis change.

The network receives the original and transported one-level cofactor
statistics for each input. The axis carrying the new signal and its
controls are indicated, without exposing the input order. Candidate
scores share weights. Index zero is the identity transformation.
"""
from coordinates import actions,permutations,diagram,evaluate,ROOT,key,HERE,np,Path,lru_cache
from axis_model import torch,nn,quantize_model,read
KIND='coordinate-delta-v1'

def signature():return key(Path(__file__),HERE/'coordinates.cpp',HERE/'coordinates.py')

@lru_cache(None)
def roles(n):
    values=np.zeros((len(actions(n)),n,2),np.float32)
    for r,(i,j,k,_) in enumerate(actions(n)[1:],1):
        values[r,i,0]=1.
        values[r,j,1]=1.
        if k!=-1:values[r,k,1]=1.
    return values

def inputs(x,ids):
    n=x.size(-2)
    axes=torch.from_numpy(roles(n))[ids]
    fee=torch.from_numpy(permutations(n)[1])[ids].float()
    table=x.float()
    w=table[:,0,0,0].clamp_min(1.)[:,None,None,None]
    norm=table/w
    norm[:,:,:,6:8]*=2./(1<<n)
    norm[:,:,:,9:11]*=2./(1<<n)
    norm[:,:,:,14]/=7.
    return norm,axes,fee,w.reshape(-1,1)

class Pivot(nn.Module):
    def __init__(self,width=32,mode='delta'):
        super().__init__()
        if mode not in ('delta','blind','single','linear','shuffle'):raise ValueError('mode')
        self.mode=mode
        if mode=='linear':
            self.lin=nn.Linear(16,1,bias=False)
        else:
            self.encode=nn.Sequential(nn.Linear(16,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
            self.exchange=nn.Sequential(nn.Linear(2*width+2,width),nn.SiLU(),nn.Linear(width,width))
            self.gate=nn.Linear(width,1)
            self.read=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,x,roles,price,count,hide=False):
        if self.mode=='blind' or hide:x=x[:,:1].expand_as(x)
        if self.mode=='linear':
            v=self.lin(x).squeeze(-1).sum(2)
        else:
            z=self.encode(x)
            change=z-z[:,:1]
            if self.mode=='single':
                change=torch.zeros_like(change)
                roles=torch.zeros_like(roles)
            nodes=self.exchange(torch.cat((z,change,roles),3))
            a=self.gate(nodes).softmax(2)
            read=torch.cat((nodes.sum(2),(nodes*a).sum(2),nodes.amax(2)),2)
            v=self.read(read).squeeze(-1)
        # Estimate cost change per original function. Charge a deterministic
        # fee in the teacher's units, including at inference.
        return (v-v[:,:1])*count*6.+price

class Policy:
    def __init__(self,path,*,q8=False,hide=False):
        meta,w=read(path)
        if meta['kind']!=KIND or meta['code']!=signature():raise ValueError('unrecognized coordinate checkpoint')
        net=Pivot(**meta['config'])
        net.load_state_dict(w)
        self.net=quantize_model(net) if q8 else net.eval()
        self.hide=hide
    @torch.inference_mode()
    def predict(self,x):
        # Chunk extremely broad action sets, retaining a common anchor.
        scores=[]
        for i in range(1,len(x),256):
            idx=np.r_[0,i:min(i+256,len(x))]
            data=inputs(torch.from_numpy(x[idx].astype(np.float32))[None],torch.from_numpy(idx)[None])
            val=self.net(*data,hide=self.hide).squeeze(0)
            if not torch.isfinite(val).all():raise ArithmeticError('coordinate logits')
            scores.extend(val.tolist()[int(i>1):])
        return np.asarray(scores)

def estimate(x,policy):
    if not isinstance(policy,str):return policy.predict(x)
    n=x.shape[1]
    a=x.astype(np.float64)
    fee=permutations(n)[1]
    if policy=='first':return (a[...,14]+4*a[...,15]).min(1)+fee
    if policy=='reuse':return (a[...,14]+4*a[...,15]).mean(1)*n/2+fee
    if policy=='depend':return a[...,14].sum(1)*.5+fee
    if policy=='variation':return a[...,6].sum(1)*(14./(1<<n))+fee
    if policy=='density':return a[:,0,9]*(14./(1<<n))*n+fee
    raise ValueError('strategy')

def proposals(x,policy,k,linear=False):
    n=x.shape[1]
    scores=estimate(x,policy)
    idx=np.argsort(scores[1:1+n*(n-1) if linear else None],kind='stable')+1
    order=np.r_[0,idx[:k]]
    return order,int(order[np.argmin(scores[order])])

def choose(n,roots,policy,k=3,linear=False):
    if policy=='identity':cand=[0]
    else:
        x,_,_=evaluate(n,roots)
        cand,_=proposals(x,policy,k,linear)
    _,c,b=evaluate(n,roots,subset=cand,full=True)
    idx=int(c.argmin())
    return int(cand[idx]),b[idx].tolist(),int(c[idx]),int(c[0])
