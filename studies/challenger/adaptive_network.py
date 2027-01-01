"""Autoregressive counterfactual repair and independent graph valuation.

Each demonstration consists of a request, an optional measured reference
program, a target and the constructive decisions that achieved it. The
decoder never sees a design identifier or a candidate number. At test
time all requested target values are chosen before a proposal is made.
"""
from pathlib import Path
from dataclasses import astuple
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from adaptive_program import Action,LEVELS,KEYS,require,sha,code as language
from adaptive_signals import normalize,proxies,code as measurements
from package import store,read


def code():return sha(Path(__file__).read_bytes()+(measurements()+language()).encode())


ORDER=(9,10,11,0,1,3,2,4,5,6,7,8)
SIZE=sum(LEVELS)
DEPTH=len(LEVELS)
VOCAB=max(LEVELS)
CARD=tuple(LEVELS[i] for i in ORDER)
BOS=SIZE
TARGETS=6
CONTEXT=SIZE+4
RATES=(.065,.16)


def raw_tokens(actions):
    return torch.tensor([astuple(a) for a in actions],dtype=torch.long)


def hot(tokens):
    return torch.cat([F.one_hot(tokens[...,j],n).float() for j,n in enumerate(LEVELS)],-1)


def masking(t):
    mask=torch.ones_like(t,dtype=torch.bool)
    mask[...,7]=mask[...,8]=t[...,6]==3
    mask[...,10]=t[...,9]!=0
    return mask


def center(x):
    u=x.mean(0)
    v=x.std(0,unbiased=False).clamp_min(.03)
    return u,v


class Scale(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer('origin',torch.zeros(n))
        self.register_buffer('spread',torch.ones(n))

    def fit(self,x):
        u,v=center(x.flatten(0,-2))
        self.origin.copy_(u)
        self.spread.copy_(v)
        return self

    def forward(self,x):
        return ((x-self.origin)/self.spread).clamp(-5,5)


def achievement(y,width):
    # Normalized absolute cost, delay and a timing margin bit. D is
    # measured in ns. A reference is an actual preceding submission.
    area,delay=y.unbind(-1)
    return torch.stack((torch.ones_like(area),((area/width).log()-3.2)/.25,
        (delay-1.65)/.48,torch.sign(2.-delay)),-1).clamp(-4,4)


def reference(a,y,width):
    return torch.cat([hot(a),achievement(y,width)],-1)


def requests(rank,now,then=None):
    a,d=now.unbind(-1)
    gain=advance=torch.zeros_like(a)
    if then is not None:
        a0,d0=then.unbind(-1)
        gain=(a0.log()-a.log())/.075
        advance=(d0-d)/.35
    return torch.stack([torch.ones_like(a),1.-2.*rank,
        (2.-d)/.4,torch.sign(2.-d),gain,advance],-1).clamp(-3,3)


def ask(w,base=None,effort=0):
    """Causal targets. There is no access to an unseen implementation."""
    ref=torch.zeros(1,CONTEXT)
    margin=(.12,.26,.36)[effort%3] if w>=32 else (.35,.52,.63)[effort%3]
    if base is None:
        cost=torch.tensor([[float(w*23),2.-margin]])
        goal=requests(torch.tensor([.0]),cost)
    else:
        action,area,delay=base
        obs=torch.tensor([[area,delay]],dtype=torch.float32)
        ref=reference(raw_tokens([action]),obs,torch.tensor([float(w)]))
        if delay>2.:gain=-.025 if delay>2.18 else .0
        else:gain=(.045,.07,.035)[effort%3]
        target=torch.tensor([[area*(1.-gain),min(2.-margin,delay+.10)]],dtype=torch.float32)
        goal=requests(torch.tensor([.0]),target,obs)
    return ref,goal


class Writer(nn.Module):
    """A recurrent decoder over grammar tokens with return conditioning."""
    def __init__(self,source_size,width=64,latent=32):
        super().__init__()
        self.cfg=dict(source_size=source_size,width=width,latent=latent)
        self.width=width
        self.norm=Scale(source_size)
        self.semantic=nn.Sequential(nn.Linear(source_size,width),nn.SiLU(),nn.Dropout(.06))
        self.context=nn.Sequential(nn.Linear(width+CONTEXT+TARGETS,width),nn.Tanh())
        self.symbol=nn.Embedding(SIZE+1,latent)
        self.position=nn.Embedding(DEPTH,latent)
        self.decoder=nn.GRU(2*latent+width,width,batch_first=True)
        self.out=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,VOCAB))
        self.register_buffer('offset',torch.tensor([sum(CARD[:i]) for i in range(DEPTH)]))
        self.register_buffer('valid',torch.arange(VOCAB)[None,:]<torch.tensor(CARD)[:,None])
        self.register_buffer('order',torch.tensor(ORDER))

    def condition(self,source,state,goal):
        s=self.semantic(self.norm(source))
        return self.context(torch.cat((s,state,goal),-1))

    def logits(self,source,state,goal,tokens):
        ctx=self.condition(source,state,goal)
        t=tokens[:,self.order]
        inputs=torch.cat((t.new_full((len(t),1),BOS),(t+self.offset)[:,:-1]),1)
        positions=torch.arange(DEPTH)[None,:].expand(len(t),-1)
        x=torch.cat((self.symbol(inputs),self.position(positions),ctx[:,None,:].expand(-1,DEPTH,-1)),-1)
        seq,_=self.decoder(x,ctx[None])
        return self.out(seq).masked_fill(~self.valid[None],-1.e5)

    def loss(self,source,state,goal,tokens):
        pred=self.logits(source,state,goal,tokens)
        target=tokens[:,self.order]
        mask=masking(tokens)[:,self.order]
        nll=F.cross_entropy(pred.transpose(1,2),target,reduction='none')
        return (nll*mask).sum()/mask.sum().clamp_min(1)

    @torch.no_grad()
    def generate(self,source,ref,goal,*,n=128,seed=991,temperature=.88,guidance=1.6):
        require(n>=1 and temperature>0 and source.shape[0]==ref.shape[0]==goal.shape[0]==1,'batch')
        self.eval()
        rng=torch.Generator().manual_seed(seed)
        inputs=source.expand(2*n,-1)
        state=ref.expand(2*n,-1)
        goals=torch.cat((goal.expand(n,-1),torch.zeros_like(goal).expand(n,-1)))
        ctx=self.condition(inputs,state,goals)
        hidden=ctx[None]
        prev=torch.full((2*n,),BOS,dtype=torch.long)
        codes=torch.zeros(n,DEPTH,dtype=torch.long)
        loglikelihood=torch.zeros(n)
        for i,(field,count) in enumerate(zip(ORDER,CARD,strict=True)):
            step=torch.full_like(prev,i)
            x=torch.cat((self.symbol(prev),self.position(step),ctx),-1)[:,None,:]
            out,hidden=self.decoder(x,hidden)
            logits=self.out(out[:,0])[:,:count]
            cond,marginal=logits.chunk(2)
            logits=marginal+guidance*(cond-marginal)
            logp=(logits/temperature).log_softmax(-1)
            y=torch.multinomial(logp.exp(),1,generator=rng).squeeze(1)
            y[0]=logp[0].argmax()
            keep=masking(codes)[:,field]
            y=torch.where(keep,y,torch.zeros_like(y))
            codes[:,field]=y
            prev=(y+self.offset[i]).repeat(2)
            loglikelihood+=keep*logp.gather(1,y[:,None]).squeeze(1)
        result=[]
        for k,row in enumerate(codes.tolist()):
            a=Action(*row)
            require(a.normalize()==a,'invalid sampled action')
            result.append((a,float(loglikelihood[k])))
        return result


def profile(source,tokens,x):
    """No mapped label is used to describe a candidate."""
    design=np.repeat(np.asarray(source,dtype=np.float32)[None],len(x),axis=0)
    a=hot(tokens).numpy()
    px=np.log1p(proxies(x))
    slim=np.concatenate((design,a,px),1)
    full=np.concatenate((design,a,normalize(x)),1)
    return tuple(torch.as_tensor(z,dtype=torch.float32) for z in (px,slim,full))


class Linear(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.cfg=dict(n=n)
        self.norm=Scale(n)
        self.register_buffer('coef',torch.zeros(n,2))
        self.register_buffer('bias',torch.zeros(2))

    def fit(self,x,y,reg=2.):
        t=self.norm.fit(x)(x).double()
        z=y.log().double()
        u=z.mean(0)
        if t.shape[1]>t.shape[0]:
            inv=t@t.T+reg*torch.eye(t.shape[0],dtype=t.dtype)
            b=t.T@torch.linalg.solve(inv,z-u)
        else:
            inv=t.T@t+reg*torch.eye(t.shape[1],dtype=t.dtype)
            b=torch.linalg.solve(inv,t.T@(z-u))
        self.coef.copy_(b.float())
        self.bias.copy_(u.float())
        return self

    def forward(self,x):return self.norm(x)@self.coef+self.bias


class Value(nn.Module):
    """Residual on a separately fitted linear analytical-cover baseline."""
    def __init__(self,n,p,width=72):
        super().__init__()
        self.cfg=dict(n=n,p=p,width=width)
        self.ordinary=Linear(p)
        self.norm=Scale(n)
        self.block=nn.Sequential(nn.Linear(n,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.08),
            nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
        self.register_buffer('rates',torch.tensor(RATES))

    def forward(self,x,px):
        return self.ordinary(px)+self.block(self.norm(x))*self.rates

    def loss(self,x,px,y):
        logcost=y.log()
        pred=self(x,px)
        err=(pred-logcost)/self.rates
        centered=err-err.mean(1,keepdim=True)
        loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.8)
        loss+=F.smooth_l1_loss(centered,torch.zeros_like(centered),beta=.45)
        t=(math.log(2.)-pred[...,1])/.085
        gate=F.binary_cross_entropy_with_logits(t,(y[...,1]<=2.).float())
        return loss+.15*gate


MODELS={'Writer':Writer,'Value':Value,'Linear':Linear}


def save(path,model,metadata):
    return store(path,model.state_dict(),dict(engine=code(),model=type(model).__name__,
        cfg=model.cfg,params=sum(p.numel() for p in model.parameters()),metadata=metadata))


def load(path):
    data,state=read(path)
    require(data['engine']==code() and data['model'] in MODELS,'unexpected checkpoint')
    model=MODELS[data['model']](**data['cfg'])
    require(all(torch.isfinite(v).all() for v in state.values()),'invalid parameters')
    model.load_state_dict(state,strict=True)
    return model.eval(),data

