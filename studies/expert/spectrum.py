"""A permutation-equivariant policy over candidate support spectra.

Each instruction pools competition among the five ways to join its input
pair, and messages from gates incident on either signed input. A survival
head blends two-gate, three-gate and longer continuations. A deployment
can also combine the distribution with a separately identified frozen
program Transformer. Bounded exact search is used for labels only.
"""
from fibers import direct,WIDTH,version as spectrum_code,sha,check
from operand import indices,PURE,Empty,encode,address,fingerprint
from package import store,read,quantized,dynamic,replace
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import math


KIND='support-spectrum-policy-v1'
CHANNELS=len(PURE)+WIDTH


def code():
    return sha(Path(__file__).read_bytes()+spectrum_code().encode()+fingerprint().encode())


class Message(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.pre=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU())
        self.literal=nn.Sequential(nn.Linear(4*h,h),nn.SiLU())
        self.combine=nn.Sequential(nn.Linear(4*h,h),nn.SiLU(),nn.Linear(h,h))

    def forward(self,x,n):
        left,right,parity,slots=indices(n,x.device)
        batch,m,h=x.shape
        v=self.pre(x)
        grouped=v.reshape(batch,m//5,5,h)
        competition=grouped.mean(2,keepdim=True).expand_as(grouped).reshape_as(v)
        incoming=v[:,slots]
        signal=torch.cat((incoming.mean(2),incoming.amax(2)),2)
        def opposite(z):return z.reshape(batch,n,2,-1).flip(2).reshape_as(z)
        live=self.literal(torch.cat((signal,opposite(signal)),2))
        center=.5*(live+opposite(live))
        def readout(a):return torch.where(parity[None,:,None],center[:,a],live[:,a])
        a=readout(left);b=readout(right)
        return x+self.combine(torch.cat((v,v-competition,(a+b)*.5,(a-b).abs()),2))


class Decoder(nn.Module):
    def __init__(self,width=40,layers=2,mode='full'):
        super().__init__()
        check(mode in ('full','plain','unsigned','polarity','local'),'support ablation')
        check(8<=width<=192 and 0<=layers<=6,'hyperparameters')
        self.mode=mode
        mask=torch.ones(CHANNELS)
        if mode=='plain':mask[len(PURE):]=0
        if mode=='unsigned':mask[-10:]=0
        if mode=='polarity':mask[len(PURE):-10]=0
        self.register_buffer('allowed',mask)
        self.register_buffer('mu',torch.zeros(CHANNELS))
        self.register_buffer('sigma',torch.ones(CHANNELS))
        self.encoder=nn.Sequential(nn.Linear(CHANNELS,width),nn.SiLU(),nn.Linear(width,width))
        self.layers=nn.ModuleList(Message(width) for i in range(layers))
        self.norm=nn.LayerNorm(width)
        self.decode=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
        self.hazard=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self,x,n):
        check(x.shape[1:]==(n*(n-1)*5//2,CHANNELS),'feature shape')
        value=((x.float()-self.mu)/self.sigma).clamp(-8,8)*self.allowed
        edges=self.encoder(value)
        for layer in self.layers:
            if self.mode=='local':
                v=layer.pre(edges)
                u=layer.literal(torch.cat([v]*4,2))
                edges=edges+layer.combine(torch.cat((v,u,v,u),2))
            else:edges=layer(edges,n)
        edges=self.norm(edges)
        logits=self.decode(edges).transpose(1,2)
        boundary=self.hazard(torch.cat([edges.mean(1),edges.amax(1)],1))
        return logits,boundary


def conditional(logits,boundary,n):
    # Beyond six signals only distance two has a complete oracle.
    # Do not assign censored states there to a three-gate class.
    p,q=boundary.unbind(1)
    a=F.logsigmoid(p);more=F.logsigmoid(-p)
    if n>6:
        weight=torch.stack((a,torch.full_like(a,-torch.inf),more),1)
    else:
        weight=torch.stack((a,more+F.logsigmoid(q),more+F.logsigmoid(-q)),1)
    logp=logits.log_softmax(2)
    return torch.logsumexp(weight[:,:,None]+logp,1),weight


def bundle(path,net,meta,int8=False):
    values=net.state_dict()
    if int8:
        for name,module in net.named_modules():
            if isinstance(module,nn.Linear):
                q,s=quantized(values.pop(name+'.weight'))
                values[name+'.int8']=q
                values[name+'.scale']=s
    info=dict(meta,kind=KIND,code=code(),precision='int8' if int8 else 'float32')
    return store(path,values,info)


def restore(path):
    info,values=read(path)
    check(info.get('kind')==KIND and info.get('code')==code(),'spectrum version')
    net=Decoder(**info['architecture'])
    replacements={}
    q8=info['precision']=='int8'
    check(q8 or info['precision']=='float32','encoding')
    check(torch.equal(values['allowed'],net.allowed),'invalid channels')
    if q8:
        for name,layer in net.named_modules():
            if not isinstance(layer,nn.Linear):continue
            q=values.pop(name+'.int8');s=values.pop(name+'.scale')
            check(q.shape==layer.weight.shape and s.shape==(layer.out_features,),'quantized shape')
            values[name+'.weight']=q.float()*s[:,None]
            replacements[name]=dynamic(q,s,values[name+'.bias'])
    check(all(torch.isfinite(v).all() for v in values.values()) and
          bool((values['sigma']>0).all()),'nonfinite parameters')
    net.load_state_dict(values,strict=True)
    for name,layer in replacements.items():replace(net,name,layer)
    return net.eval(),info


def observe(batch):
    x=encode(batch,Empty()).astype(np.float16)
    f=direct(batch)
    return torch.from_numpy(np.concatenate((x[:,:,PURE],f),axis=2))


class Policy:
    def __init__(self,path,companion=None,weight=1.):
        self.net,self.meta=restore(path)
        self.companion=companion
        self.weight=weight
        check(math.isfinite(weight) and 0<=weight<=1 and (companion is not None or weight==1),'interpolation')
        self.fallbacks=0
        self.calls=0
    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        self.calls+=len(batch)
        if n>12 or any(p.mask.bit_length()>256 for _,p in batch) or self.weight==0:
            self.fallbacks+=len(batch)
            check(self.companion is not None,'spectrum bounds')
            return self.companion.predict(batch)
        obs=observe(batch)
        z,_=conditional(*self.net(obs,n),n)
        check(bool(torch.isfinite(z).all()),'spectrum logits')
        if self.weight<1:
            p=self.companion.predict(batch)
            z=z*self.weight+torch.from_numpy(p[:,address(n)])*(1-self.weight)
        result=torch.full((len(batch),5*n*n),-1.e4)
        result[:,address(n)]=z
        return result.log_softmax(1).numpy()
