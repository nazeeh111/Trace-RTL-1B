"""An equivariant graph network over observable signals, not over the hidden program."""
import torch
from torch import nn
import torch.nn.functional as F

class Layer(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.to_node=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,2*h))
        self.local=nn.Linear(h,h)
        self.mix=nn.Linear(h,h)
        self.norm=nn.LayerNorm(h)
    def forward(self,e):
        summary=torch.cat([e.mean(2),e.amax(2)],-1)
        left,right=self.to_node(summary).chunk(2,-1)
        z=self.local(e)+left.unsqueeze(2)+right.unsqueeze(1)
        return self.norm(e+self.mix(F.silu(z)))

class Triad(Layer):
    """Correlate the sets of intervening third signals for each candidate pair."""
    def __init__(self,h):
        super().__init__(h)
        self.qk=nn.Linear(h,h//2,bias=False)
        self.merge=nn.Linear(h//4,h,bias=False)
    def forward(self,e):
        summary=torch.cat([e.mean(2),e.amax(2)],-1)
        left,right=self.to_node(summary).chunk(2,-1)
        q,k=self.qk(e).chunk(2,-1)
        p=torch.matmul(q.permute(0,3,1,2),k.permute(0,3,2,1))
        z=self.local(e)+left.unsqueeze(2)+right.unsqueeze(1)+self.merge(p.permute(0,2,3,1)/e.shape[1])
        return self.norm(e+self.mix(F.silu(z)))

class Builder(nn.Module):
    def __init__(self,h=64,depth=4,features=16,triangle=False):
        super().__init__()
        self.input=nn.Linear(features,h)
        self.blocks=nn.ModuleList([(Triad if triangle else Layer)(h) for _ in range(depth)])
        self.out=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,5))
        self.register_buffer('scale',torch.tensor(([4.]*8+[4.]*4+[32.]*4+[3.]*24)[:features]))
    def forward(self,x):
        e=F.silu(self.input(x*self.scale))
        for layer in self.blocks:e=layer(e)
        z=self.out(e)
        n=e.size(1)
        flip=z.transpose(1,2)[:,:,:,[0,2,1,3,4]]
        mask=torch.ones(n,n,device=z.device,dtype=torch.bool).tril()
        return ((z+flip)*.5).masked_fill(mask[None,:,:,None],-1e4).flatten(1)

def small_oracle(x):
    # Residual classification error with a single candidate gate.
    bins=x[...,:8].unflatten(-1,(4,2))
    xor=bins[:,:, :,1]+bins[:,:,:,2]
    yes=torch.cat([bins[:,:,:,[3,2,1,0]],xor.unsqueeze(-2)],-2)
    no=bins.sum(-2,keepdim=True)-yes
    e=yes.amin(-1)+no.amin(-1)
    return (-100*e).masked_fill(torch.ones(e.size(1),e.size(1),device=x.device,dtype=torch.bool).tril()[None,:,:,None],-1e4).flatten(1)
