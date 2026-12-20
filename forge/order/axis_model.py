"""Predict the future cost of an elimination from local order exchanges.

The two-step difference C(i)+C(j|i)-C(j)-C(i|j) is exact. Any continuation
after that pair has the same remaining functions. Learned messages predict
how much the exchange matters when the two variables need not be adjacent.
"""
from cofactors import ROOT,records,split,canonical,key,np
from pathlib import Path
import sys
sys.path.append(str(ROOT/'recover'))
from package import quantize_model,read,store,sha
from torch import nn
import torch

KIND='cofactor-exchanges-v1'
def signature():return key(Path(__file__))
# One row for a variable, one more for each ordered pair. No labels,
# future order, depth or parent name are exposed as model inputs.
def inputs(raw):
    r=raw.float()
    first=r[:,0]
    rest=r[:,1:]
    denom=first[:,0,0].clamp_min(1.)
    def features(z):
        w=denom.view(len(r),*([1]*(z.ndim-1)))
        q=z[...,:14]/w
        span=z[...,15:16].clamp_min(1.)
        influence=q[...,8:10]/span
        delta=(z[...,13:14]-z[...,0:1])/w
        step=z[...,14:15]/w/7
        return torch.cat([q[...,:8],influence,q[...,10:],delta,step],-1)
    unary=features(first)
    a=features(rest)
    left=unary[:,:,None,-1]+a[...,-1]
    exchanged=left-left.transpose(1,2)
    return unary,torch.cat([a,a.transpose(1,2),exchanged.unsqueeze(-1)],-1)

class Exchange(nn.Module):
    def __init__(self,width=48,mode='paired'):
        super().__init__()
        if mode not in ('paired','local','linear') or not 8<=width<=128:raise ValueError('exchange architecture')
        self.mode=mode
        if mode!='linear':self.one=nn.Sequential(nn.Linear(16,width),nn.SiLU(),nn.Linear(width,width))
        if mode=='paired':
            self.query=nn.Linear(width,width,bias=False)
            self.key=nn.Linear(width,width,bias=False)
            self.pair=nn.Linear(33,width)
            self.mlp=nn.Sequential(nn.SiLU(),nn.Linear(width,width),nn.SiLU())
            self.head=nn.Sequential(nn.Linear(4*width,width),nn.SiLU(),nn.Linear(width,1))
        elif mode=='local':
            self.head=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,1))
        else:self.linear=nn.Linear(33,1,bias=False)
    def forward(self,x,a,mask=False):
        if self.mode=='linear':return self.linear(a).mean(2).squeeze(-1)
        h=self.one(x)
        if self.mode=='local':
            return self.head(torch.cat([h,h.mean(1,keepdim=True).expand_as(h)],-1)).squeeze(-1)
        if mask:a=torch.zeros_like(a)
        z=self.mlp(self.query(h)[:,:,None]+self.key(h)[:,None]+self.pair(a))
        n=x.shape[1]
        eye=torch.eye(n,dtype=torch.bool,device=x.device)[None,:,:,None]
        avg=z.masked_fill(eye,0.).sum(2)/(n-1)
        low=z.masked_fill(eye,torch.inf).amin(2)
        high=z.masked_fill(eye,-torch.inf).amax(2)
        return self.head(torch.cat([h,avg,low,high],-1)).squeeze(-1)

class Policy:
    def __init__(self,path,int8=False,mask=False):
        meta,w=read(path)
        if meta.get('kind')!=KIND or meta['code']!=signature():raise ValueError('ordering network')
        net=Exchange(**meta['config'])
        net.load_state_dict(w)
        self.net=quantize_model(net) if int8 else net.eval()
        self.mask=mask
    @torch.inference_mode()
    def scores(self,records):
        scores=self.net(*inputs(torch.from_numpy(records)),self.mask)
        if not torch.isfinite(scores).all():raise ArithmeticError('cofactor logits')
        return scores.numpy()

def rank(raw,method):
    if not isinstance(method,str):return method.scores(raw)
    r=raw.astype(np.float64)
    b,n=r.shape[0],r.shape[2]
    if method=='natural':return np.broadcast_to(np.arange(n),(b,n))
    x=r[:,0,:,14];size=r[:,0,:,13]
    if method=='size':return x+4*size
    if method=='influence':return -r[:,0,:,8]
    if method=='support':return size
    costs=x[:,:,None]+r[:,1:,:,14]
    if method=='swap':return (costs-costs.transpose(0,2,1)).sum(2)
    if method=='lookahead':
        second=costs+4*r[:,1:,:,13]
        return np.where(np.eye(n,dtype=bool)[None],np.inf,second).min(2)
    raise ValueError('unknown heuristic')

def search(n,roots,method):
    remain=list(range(n))
    order=[];price=0;actions=0
    roots=canonical(n,roots)
    while roots and len(remain)>=2:
        k=len(remain)
        # Extremely broad frontiers are subsampled for inference only.
        # Cost accounting and the realization keep every output.
        small=len(roots)<=192
        values=records(k,roots if small else roots[::(len(roots)+191)//192])
        j=int(rank(values[None],method)[0].argmin())
        paid,roots=split(k,roots,j)
        if small and (paid!=values[0,j,14] or len(roots)!=values[0,j,13]):raise ArithmeticError('cost mismatch')
        price+=paid
        order.append(remain.pop(j))
        actions+=k*k
    if roots:raise ArithmeticError('nonterminal')
    return order+remain,price,actions
