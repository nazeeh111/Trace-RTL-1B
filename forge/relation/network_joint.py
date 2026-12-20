"""A gate policy with exact symmetries of the two replacement sites.

A two-bit code has three nonconstant linear forms over GF(2). For each
form we describe required and preferred signs. The latter identifies
three-corner rows which do not force any linear form by themselves.
An even and an odd encoder allow independent changes of output polarity.
The product of all three odd parts survives both polarity changes.
"""
from specification import ROOT
from pathlib import Path
import math,hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from build import pack,load_model,entropy_score,fold_score
from stream import features
from network import Layer,Triad
from package import read,store,quantize_model

def signature():
    return hashlib.sha256(b''.join(f.read_bytes() for f in (
            Path(__file__),ROOT/'recover/sample.cpp',ROOT/'recover/network.py'))).hexdigest()

def forms(r):
    a,b,c,d=r
    for x,y,z,w in ((a,c,b,d),(a,b,c,d),(a,d,b,c)):
        # Rows forced by the projection. On a row with three admissible
        # vectors, keep a separate feature for the side with two witnesses.
        u=x|y;v=z|w
        hard=u^v
        soft=u&v&((x&y)^(z&w))
        yield v&hard,hard,z&w&soft,soft

def measure(samples):
    n=len(samples[0][0])
    words=max((p.mask.bit_length()+63)//64 for x,p in samples)
    x=pack((i for xx,p in samples for i in xx),words).reshape(len(samples),n,words)
    r=pack((i for xx,p in samples for i in p.allowed),words).reshape(len(samples),4,words)
    m=pack((p.mask for xx,p in samples),words)
    return x,r.transpose(1,0,2),m

def encode(samples):
    x,r,m=measure(samples)
    cols=[]
    def size(q):
        return np.bitwise_count(q).sum(-1,dtype=np.float32)
    total=size(m)
    for y,w,z,u in forms(r):
        first=features(x,y,w,16)
        last=features(x,z,u,8)
        a,b=[(size(v)/total)[:,None,None,None] for v in (w,u)]
        weights=np.broadcast_to(np.concatenate([a,b],axis=-1),(*first.shape[:3],2))
        cols.append(np.concatenate([first,last,weights],axis=-1))
    return torch.from_numpy(np.stack(cols,-2))

class Joint(nn.Module):
    def __init__(self,h=48,layers=3,d=16,tri=False,mode='joint'):
        super().__init__()
        self.mode=mode
        if mode not in ('joint','separate','linear','raw'):raise ValueError('relation policy')
        self.register_buffer('scale',torch.tensor([4.]*12+[32.]*4+[4.]*8+[1.,1.]))
        self.register_buffer('inverted',torch.tensor([1,0,3,2,5,4,7,6,*range(8,16),17,16,19,18,21,20,23,22,24,25]))
        if mode!='raw':
            self.phi=nn.Sequential(nn.Linear(26,2*d),nn.SiLU(),nn.Linear(2*d,d))
            self.projection=nn.Linear(d*4,h)
        else:self.projection=nn.Linear(3*26,h)
        self.blocks=nn.ModuleList([(Triad if tri else Layer)(h) for _ in range(layers)])
        self.out=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,5))
    def forward(self,x):
        data=x*self.scale
        if self.mode=='raw':state=data.flatten(-2)
        else:
            if self.mode=='separate':data=F.pad(data[...,:2,:16],(0,10,0,1))
            a=self.phi(data)
            b=self.phi(data.index_select(-1,self.inverted))
            e,f,g=((a+b)*.5).unbind(-2)
            q,r,s=(a-b).unbind(-2)
            t=q*r*s
            if self.mode=='linear':t=torch.zeros_like(t)
            state=torch.cat([e+f,(e-f).abs(),g,t],dim=-1)
        h=F.silu(self.projection(state))
        for layer in self.blocks:h=layer(h)
        y=self.out(h)
        i=y.shape[1]
        flip=y.transpose(1,2)[:,:,:,[0,2,1,3,4]]
        mask=torch.ones(i,i,dtype=torch.bool,device=x.device).tril()
        return ((y+flip)*.5).masked_fill(mask[None,:,:,None],-1.e4).flatten(1)

def obtain(path):
    if path in ('random','entropy','fold','uniform','greedy'):return path
    if str(path).startswith('base:'):return ('base',load_model(str(path)[5:]))
    quant=str(path).startswith('q8:')
    path=Path(str(path)[3:]) if quant else Path(path)
    meta,weights=read(path)
    if meta.get('kind')!='pair-rel-v1' or meta.get('code')!=signature():raise ValueError('relation checkpoint mismatch')
    net=Joint(**meta['config'])
    net.load_state_dict(weights)
    return quantize_model(net) if quant else net.eval()

@torch.inference_mode()
def score(batch,model,rng,chunk=64):
    n=len(batch[0][0])
    if model in ('uniform','random'):
        a=rng.random((len(batch),n,n,5),dtype=np.float32)
        if model=='uniform':a*=0
        a[:,*np.tril_indices(n),:]=-1.e4
        return a.reshape(len(batch),-1)
    parts=[]
    for i in range(0,len(batch),chunk):
        cells=batch[i:i+chunk]
        if isinstance(model,Joint):
            y=model(encode(cells))
        else:
            # A frozen single-output solver sees all three projections,
            # with the full paired constraint retained at termination.
            baseline=fold_score if model=='fold' else entropy_score if model=='entropy' else model[1]
            x,r,_=measure(cells)
            f=40 if model=='fold' else 16
            preds=[]
            for t,care,_,_ in forms(r):
                pred=baseline(torch.from_numpy(features(x,t,care,f)))
                pred=pred.log_softmax(1).masked_fill(torch.from_numpy(~care.any(-1))[:,None],-1.e4)
                preds.append(pred)
            y=torch.stack(preds).logsumexp(0)
            mask=torch.ones(n,n,dtype=torch.bool).tril()
            y=y.view(len(cells),n,n,5).masked_fill(mask[None,:,:,None],-1.e4).flatten(1)
        parts.append(y.log_softmax(1).numpy())
    return np.concatenate(parts)

