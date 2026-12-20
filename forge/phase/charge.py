"""Predict the final technology cost of a Boolean graph via signed cell demand.

A message can cross one chosen multi-input cell in either direction.
Learned demand and cost corrections use actual mapped area labels, never
a map or a timing result for the design under evaluation.
"""
from virtual import annotation,merge,ROOT,sha,LIB_HASH
from fit import run,parser,code,tensors,quantize_model,torch
from representation import DIM
from pathlib import Path
from torch import nn
from torch.nn import functional as F
KIND='signed-cut-charge-v1'

def signature():
    return sha(code().encode()+LIB_HASH.encode()+b''.join(
            Path(__file__).with_name(k).read_bytes() for k in ('virtual.py','cover.cpp','charge.py')))

def collapse(w,group):
    return w.new_zeros(int(group[-1])+1).index_add_(0,group,w)

class Propagate(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.fwd=nn.Linear(h,h//2,bias=False)
        self.back=nn.Linear(h,h//2,bias=False)
        self.proj=nn.Sequential(nn.Linear(h*3,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h))
    def forward(self,u,index,valid,degree):
        down=(self.fwd(u)[index]*valid[:,:,None]).sum(1)*.5
        outgoing=self.back(u)[:,None]*valid[:,:,None]
        up=outgoing.new_zeros(len(u),outgoing.size(-1)).index_add_(
                0,index.flatten(),outgoing.flatten(0,1))/degree[:,None]
        opposite=u.reshape(-1,2,u.size(1)).flip(1).reshape_as(u)
        return F.silu(u+.35*self.proj(torch.cat([u,opposite,down,up],1)))

class Demand(nn.Module):
    def __init__(self,h=24,depth=1):
        super().__init__()
        if not (8<=h<=128 and h%2==0 and 0<=depth<=6):raise ValueError('dimensions')
        self.enc=nn.Linear(DIM,h)
        self.match=nn.Linear(16,h,bias=False)
        self.polarity=nn.Parameter(torch.zeros(2,h))
        self.steps=nn.ModuleList(Propagate(h) for i in range(depth))
        self.correct=nn.Sequential(nn.Linear(h+16,h),nn.SiLU(),nn.Linear(h,2))
        self.delay=nn.Sequential(nn.Linear(2*h+DIM,h),nn.SiLU(),nn.Linear(h,2))
        self.intercept=nn.Parameter(torch.zeros(()))

    def forward(self,x,leaf,phase,crit,active,group,obs,index,valid):
        h=self.enc(x)
        u=F.silu((h[:,None]+self.polarity).flatten(0,1)+self.match(obs))
        if self.steps:
            deg=u.new_zeros(len(u)).index_add_(0,index.flatten(),valid.flatten()).clamp_min(1.)
            for op in self.steps:u=op(u,index,valid,deg)
        toggle,delta=self.correct(torch.cat([obs,u],1)).unbind(1)
        # Cells in the greedy shared cover are initially more likely.
        # Either sign may acquire cost under learned remapping.
        use=toggle+3.*(obs[:,1]-.5)
        price=(.10+obs[:,2])*torch.exp(1.6*torch.tanh(delta*.625))
        charges=(use.sigmoid()*price).reshape(-1,2).sum(1)*active
        path,strain=self.delay(torch.cat([x,u.reshape(len(x),-1)],1)).unbind(1)
        level=collapse(F.softplus(path)*crit,group)
        peak=level.new_zeros(len(level)).scatter_reduce_(0,group,active*strain,reduce='amax',include_self=True)
        arrival=.095*F.softplus(self.intercept)+.052*level+.066*peak
        return collapse(charges,group),arrival,charges

class Reference(nn.Module):
    def forward(self,x,leaf,phase,crit,active,group,obs,index,valid):
        costs=obs[:,0].reshape(-1,2).sum(1)
        height=(torch.expm1(obs[:,5]*2.5)*obs[:,1]).reshape(-1,2).amax(1)
        delay=x.new_zeros(int(group[-1])+1).scatter_reduce_(0,group,height,reduce='amax',include_self=True)
        return collapse(costs,group),.08+.058*delay,costs

class Score:
    def __init__(self,path,q8=False):
        meta,w=tensors(path)
        if meta.get('kind')!=KIND or meta.get('features')!=signature():raise ValueError('signed-charge model')
        net=Demand(**meta['config'])
        net.load_state_dict(w)
        self.model=quantize_model(net) if q8 else net.eval()

    @torch.inference_mode()
    def batch(self,graphs):
        inputs=merge([annotation(g) for g in graphs])
        a,d,c=self.model(*inputs)
        return list(zip(a.tolist(),d.tolist(),[v.numpy() for v in c.split([len(g.gates) for g in graphs])]))

    def __call__(self,g):return self.batch([g])[0]

if __name__=='__main__':
    p=parser()
    p.set_defaults(epochs=18,batch=32,width=24,depth=1,credit=.7,trade=1.4)
    run(p.parse_args(),factory=Demand,signature=signature,kind=KIND,encode=annotation,
        joiner=merge,reference=Reference())
