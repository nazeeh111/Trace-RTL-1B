"""Independent, data-free interpreter of the exported decision tree.

Training uses a NumPy traversal. Inference checks the topology first and
walks a batch of rows using torch indexing. No data loader is imported.
"""
from operand import PURE
from pathlib import Path
import torch,hashlib

def version():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def moments(x):
    z=x.index_select(2,torch.tensor(PURE)).to(torch.float16).to(torch.float64)
    high=z.max(1).values
    low=z.min(1).values
    return torch.cat((z.sum(1)/z.size(1),high,low,(z*z).sum(1)/z.size(1)),1).float()

class Tree:
    def __init__(self,tensor,count):
        if type(count)!=int or not 1<=count<=4096:raise ValueError('expert count')
        if tensor.size()!=(count-1,4) or not torch.isfinite(tensor).all():raise ValueError('tree dimensions')
        axes,self.cut,lo,hi=tensor.double().unbind(1)
        if not (axes.long()==axes).all() or (axes<0).any() or (axes>=4*len(PURE)).any():
            raise ValueError('feature bounds')
        self.k=count
        self.axes=axes.long()
        self.links=torch.stack((lo,hi),1)
        if count==1:return
        if not (self.links.long()==self.links).all():raise ValueError('routing link')
        self.links=self.links.long()
        wanted=set(range(-count,0))|set(range(1,count-1))
        if set(self.links.flatten().tolist())!=wanted:raise ValueError('routing targets')
        if ((self.links>=0)&(self.links<=torch.arange(count-1)[:,None])).any():
            raise ValueError('back edge')
    def __call__(self,x):
        if x.ndim!=2 or x.size(1)!=4*len(PURE) or not torch.isfinite(x).all():
            raise ValueError('invalid summary')
        if self.k==1:return torch.zeros(len(x),dtype=torch.long).numpy()
        state=torch.zeros(len(x),dtype=torch.long)
        index=torch.arange(len(x))
        while len(index):
            active=state[index]
            side=(x[index,self.axes[active]].double()>=self.cut[active]).long()
            state[index]=self.links[active,side]
            index=index[state[index]>=0]
        return (-1-state).numpy()
