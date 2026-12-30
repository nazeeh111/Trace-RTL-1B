"""Score *functions* over the opcode space, conditioned on the open decoder.

The cube is indexed by opcode assignments. Symmetry is deliberate. A
consistent permutation or complement of opcode bits leaves the message
passing unchanged. Numeric cost features from downstream synthesis of
partial assignments can break that symmetry in the combined network.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from safetensors import safe_open


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(x):return hashlib.sha256(x).hexdigest()


@lru_cache(maxsize=8)
def neighbors(n):
    m=n.bit_length()-1
    require(1<<m==n and m>0,'not an opcode cube')
    s=torch.arange(n)
    a=torch.zeros((n,n))
    for i in range(m):a[s,s^(1<<i)]=1./m
    return a


class Message(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.bond=nn.Linear(3*d,d)
        self.mix=nn.Linear(d,d)

    def forward(self,x,g):
        near=torch.matmul(g,x)
        # Disagreement with a one-input toggle can become an expensive
        # cut when the remaining decoder predicates are materialized.
        change=self.bond(torch.cat([x,near,(x-near).abs()],dim=-1))
        return x+self.mix(F.silu(change))


class Policy(nn.Module):
    def __init__(self,style='cube',width=24,steps=2):
        super().__init__()
        self.config=dict(style=style,width=width,steps=steps)
        require(style in ('cube','flat','semantic','point','raw'),'unknown model')
        require(4<=width<=256 and 0<=steps<=8,'model size')
        self.style=style
        cold=style in ('semantic','raw')
        self.graph=style!='flat'
        n=2*width
        cols=[i for i in range(33) if not cold or i not in (4,20,21,22,23,24,25,26)]
        self.register_buffer('cols',torch.tensor(cols,dtype=torch.int64))
        self.encode=nn.Sequential(nn.Linear(len(cols),n),nn.SiLU(),nn.Linear(n,n))
        if self.graph:
            self.row=nn.Linear(14,width)
            self.guide=nn.Linear(n,width)
            self.blocks=nn.ModuleList(Message(width) for _ in range(steps if style!='point' else 0))
            self.read=nn.Linear(n,n)
        self.transform=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,n),nn.SiLU(),nn.Linear(n,n))
        self.value=nn.Sequential(nn.Linear(3*n,n),nn.SiLU(),nn.Linear(n,1))

    def forward(self,f,c,group,sizes):
        v=self.encode(f.index_select(-1,self.cols))
        if self.graph:
            x=F.silu(self.row(c)+self.guide(v).unsqueeze(1))
            if self.style=='raw':cubic=torch.eye(c.shape[1],dtype=f.dtype)
            else:cubic=neighbors(c.shape[1])
            for b in self.blocks:x=b(x,cubic)
            v=v+self.read(torch.cat([x.mean(dim=1),x.amax(dim=1)],dim=-1))
        h=self.transform(v)+v
        mean=h.new_zeros((len(sizes),h.shape[-1])).index_add_(0,group,h)/sizes[:,None]
        others=mean.index_select(0,group)
        return self.value(torch.cat([h,h-others,others],dim=-1)).squeeze(-1)

    def scores(self,f,c):
        n=len(f)
        require(n>0,'no feasible action')
        with torch.inference_mode():
            x=torch.as_tensor(f)
            z=torch.as_tensor(c)
            return self(x,z,torch.zeros(n,dtype=torch.long),x.new_tensor([n])).numpy()


def describe(model):
    return dict(model=model.config,parameters=sum(t.numel() for t in model.parameters()))


def export(model,path,record,quant=False):
    """Portable FP32 or symmetric row-quantized INT8 tensors, CPU inference."""
    meta=dict(**describe(model),source=digest(Path(__file__).read_bytes()),record=record,
              encoding='int8' if quant else 'float32')
    tmp=path.with_name(path.name+'.work')
    tensors={}
    for k,v in sorted(model.state_dict().items()):
        a=v.detach().cpu().contiguous()
        if quant and a.ndim==2:
            scale=a.abs().amax(1,keepdim=True).clamp(min=1.e-10)/127.
            tensors[k+'.scale']=scale
            a=(a/scale).round().clamp(-127,127).to(torch.int8)
        tensors[k]=a
    save_file(tensors,str(tmp),metadata={'model':json.dumps(meta,sort_keys=True,separators=(',',':'))})
    os.replace(tmp,path)
    return digest(path.read_bytes())


def load(path):
    with safe_open(str(path),framework='pt',device='cpu') as h:
        meta=json.loads(h.metadata()['model'])
        require(meta['source']==digest(Path(__file__).read_bytes()),'model code changed')
        out=Policy(**meta['model'])
        require(meta['parameters']==describe(out)['parameters'],'parameter mismatch')
        require(meta['encoding'] in ('float32','int8'),'bad encoding')
        params={}
        used=set()
        for k,ref in out.state_dict().items():
            t=h.get_tensor(k)
            used.add(k)
            if meta['encoding']=='int8' and ref.ndim==2:
                scale=h.get_tensor(k+'.scale')
                require(t.dtype==torch.int8 and scale.shape==(ref.shape[0],1)
                        and scale.dtype==ref.dtype and (scale>0).all(),'bad int8 rows')
                t=t.float()*scale
                used.add(k+'.scale')
            require(t.shape==ref.shape and t.dtype==ref.dtype and torch.isfinite(t).all(),'invalid weights')
            if k=='cols':require(torch.equal(t,ref),'wrong input channels')
            params[k]=t
        require(used==set(h.keys()),'extra tensor')
        out.load_state_dict(params,strict=True)
    return out.eval(),meta

