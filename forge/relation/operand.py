"""Synthesize one legal gate at a time by attending to signed operands.

Each literal has an unordered neighbourhood of possible operations.
Exchange operand names and their scores exchange. All definitions and
logits are recomputed after each gate, including retained divisors.
"""
from pathlib import Path
from functools import lru_cache
import hashlib,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prior import address,encode,version,load_model
from package import read,quantize_model
KIND='operand-attention-v1'

# Remove every feature that depends on the pretrained binary solver.
# The from-scratch policy can encode at inference with no other weights.
PURE=[1+13*k+j for k in range(3) for j in (0,5,6,7,8,9,10,11,12)]+list(range(40,53))
DENSE=dict(width=2048,depth=20,heads=16,edge=40,mode='scratch')
def fingerprint():
    return hashlib.sha256(Path(__file__).read_bytes()+version().encode()).hexdigest()

@lru_cache(maxsize=24)
def tables(n):
    if not 2<=n<=20:raise ValueError('arity')
    rows=[[] for _ in range(2*n)]
    left=[];right=[];phase=[]
    for i in range(n):
        for j in range(i+1,n):
            for k in range(5):
                a,b=2*i+(k&1),2*j+((k>>1)&1)
                index=len(left)
                left.append(a);right.append(b);phase.append(k==4)
                for x in (a,b):
                    rows[x].append(index)
                    if k==4:rows[x^1].append(index)
    # XOR is symmetric in the polarity of a divisor up to output sign.
    if any(len(row)!=3*(n-1) for row in rows):raise ArithmeticError('incidence')
    return tuple(torch.tensor(x) for x in (left,right,phase,rows))

class Block(nn.Module):
    def __init__(self,w,heads):
        super().__init__()
        self.heads=heads
        self.scale=nn.LayerNorm(w)
        self.qkv=nn.Linear(w,3*w,bias=False)
        self.output=nn.Linear(w,w,bias=False)
        self.mlp=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,4*w),nn.GELU(),nn.Linear(4*w,w))
    def forward(self,x):
        b,n,w=x.shape
        q,k,v=self.qkv(self.scale(x)).view(b,n,3,self.heads,w//self.heads).permute(2,0,3,1,4)
        v=F.scaled_dot_product_attention(q,k,v)
        x=x+self.output(v.transpose(1,2).reshape(b,n,w))
        return x+self.mlp(x)

class Operands(nn.Module):
    def __init__(self,width=96,depth=3,heads=4,edge=32,mode='scratch'):
        super().__init__()
        if mode not in ('scratch','prior','edge') or not (4<=edge<=128 and
                8<=width<=2048 and 0<=depth<=28 and 1<=heads<=32 and width%heads==0):
            raise ValueError('architecture')
        self.mode=mode
        self.register_buffer('columns',torch.tensor(list(range(53)) if mode=='prior' else PURE))
        self.register_buffer('mu',torch.zeros(len(self.columns)))
        self.register_buffer('sigma',torch.ones(len(self.columns)))
        self.local=nn.Sequential(nn.Linear(len(self.columns),edge),nn.SiLU(),nn.Linear(edge,edge),nn.SiLU())
        if mode!='edge':
            self.input=nn.Linear(edge*4,width)
            self.body=nn.Sequential(*(Block(width,heads) for _ in range(depth)),nn.LayerNorm(width))
            self.context=nn.Linear(width,edge)
        self.output=nn.Sequential(nn.Linear((1 if mode=='edge' else 4)*edge,edge),nn.SiLU(),nn.Linear(edge,1))
    def calibrate(self,values):
        q=values.index_select(-1,self.columns).float()
        self.mu.copy_(q.mean(0));self.sigma.copy_(q.std(0).clamp_min(.08))
    def forward(self,x,n,mask_context=False):
        if x.size(1)!=5*n*(n-1)//2 or x.size(2)!=53:raise ValueError('actions')
        x=x.float()
        e=self.local(((x.index_select(-1,self.columns)-self.mu)/self.sigma).clamp(-8,8))
        if self.mode=='edge':features=e
        else:
            left,right,parity,idx=indices(n,x.device)
            neighbourhood=e[:,idx,:]
            literal=torch.cat([neighbourhood.mean(2),neighbourhood.amax(2)],-1)
            def opposite(token):
                return token.reshape(len(x),n,2,-1).flip(2).reshape_as(token)
            token=self.input(torch.cat([literal,opposite(literal)],-1))
            z=self.context(self.body(token))
            if mask_context:z=torch.zeros_like(z)
            def gather(keys):
                a=z[:,keys]
                avg=.5*(a+z[:,keys^1])
                return torch.where(parity[None,:,None],avg,a)
            a,b=gather(left),gather(right)
            features=torch.cat([e,.5*(a+b),(a-b).abs(),a*b],-1)
        logit=self.output(features).squeeze(-1)
        if self.mode=='prior':logit=x[...,0]+6.*torch.tanh(logit/6.)
        return logit.float()

@lru_cache(maxsize=64)
def indices(n,device):return tuple(k.to(device) for k in tables(n))

class Empty:
    def __call__(self,x):
        return x.new_zeros(len(x),x.size(1)**2*5)

class Policy:
    def __init__(self,path,decoder=None,q8=False,ablate=False):
        meta,w=read(path)
        if meta.get('kind')!=KIND or meta['code']!=fingerprint():raise ValueError('operand model')
        net=Operands(**meta['config'])
        net.load_state_dict(w)
        expected=list(range(53)) if net.mode=='prior' else PURE
        if net.columns.tolist()!=expected:raise ValueError('unexpected projection')
        self.decoder=Empty()
        if net.mode=='prior':
            if decoder is None or hashlib.sha256(Path(decoder).read_bytes()).hexdigest()!=meta['decoder']:
                raise ValueError('missing binary decoder')
            self.decoder=load_model(str(decoder))
            if q8:self.decoder=quantize_model(self.decoder)
        self.net=quantize_model(net) if q8 else net.eval()
        self.ablate=ablate

    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        x=torch.from_numpy(encode(batch,self.decoder))
        z=self.net(x,n,self.ablate)
        if not torch.isfinite(z).all():raise ArithmeticError('model unstable')
        out=torch.full((len(batch),5*n*n),-1.e4)
        out[:,address(n)]=z
        return out.log_softmax(1).numpy()

