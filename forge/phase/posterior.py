"""Infer technology cost jointly over equivalent proposals.

The neural network estimates 24 nonnegative cost components per graph
and latent corrections per component. A Gaussian update uses a verified
implementation of this same design to adjust the signal prices for the
next extraction. Only prior measurements are valid observations.
"""
from statistics_graph import atoms,signature,sha,ROOT,np
from pathlib import Path
from package import read,quantize_model
import math,torch,json
from torch import nn
from torch.nn import functional as F

TYPE='conditional-area-v1'
def code():return sha(Path(__file__).read_bytes()+signature().encode())

class Price(nn.Module):
    def __init__(self,dim=250,hidden=48,rank=6,mode='conditional'):
        super().__init__()
        if mode not in ('conditional','independent','regression'):raise ValueError('mode')
        if not (1<=dim<=512 and 1<=hidden<=256 and 1<=rank<=16):raise ValueError('dimensions')
        self.mode=mode
        self.rank=rank
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        self.net=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),
                               nn.Linear(hidden,hidden),nn.SiLU(),nn.LayerNorm(hidden))
        self.prices=nn.Linear(hidden,24)
        self.phi=nn.Linear(hidden,24*rank)
        self.raw=nn.Linear(hidden,2)
    def calibrate(self,x):
        self.mean.copy_(x.mean(0))
        self.scale.copy_(x.std(0).clamp_min(.035))
    def components(self,x,channels):
        hid=self.net(((x-self.mean)/self.scale).clamp(-7,7))
        multiplier=(1.25*torch.tanh(self.prices(hid)*.45)).exp()
        cost=multiplier*channels
        area=cost.sum(-1)
        response=.18*torch.tanh(self.phi(hid)).reshape(*cost.shape,self.rank)
        if self.mode!='conditional':response=response*0
        h=(cost.unsqueeze(-1)*response).sum(-2)/area.unsqueeze(-1)
        v,t=self.raw(hid).unbind(-1)
        noise=.02+.17*torch.sigmoid(v-1.1)
        # Input feature 1 is log(1 + AIG depth).
        delay=.075+.055*torch.expm1(x[...,1])*torch.exp(torch.tanh(t*.55))
        return area.log(),h,noise,delay,multiplier,response
    def forward(self,x,channels):
        mu,h,sigma,d,*_=self.components(x,channels)
        K=h@h.transpose(-1,-2)+torch.diag_embed(sigma.square())
        return mu,K,d

def condition(mu,K,y,count):
    """Conditional mean and variance of the remaining proposals."""
    if not 0<=count<mu.size(-1):raise ValueError('observations')
    if not count:return mu,K.diagonal(dim1=-2,dim2=-1)
    cross=K[...,count:,:count]
    # The factorization is independent of observations and never uses
    # future areas. Aggregate solves keep inference differentiable.
    update=torch.linalg.solve(K[...,:count,:count],cross.transpose(-1,-2)).transpose(-1,-2)
    delta=(update*(y[...,:count]-mu[...,:count]).unsqueeze(-2)).sum(-1)
    variance=K.diagonal(dim1=-2,dim2=-1)[...,count:]-(cross*update).sum(-1)
    return mu[...,count:]+delta,variance.clamp_min(1.e-7)

class Score:
    def __init__(self,path,q8=False):
        head,state=read(path)
        if head.get('features')!=code() or head.get('kind')!=TYPE:raise ValueError('area model')
        net=Price(**head['config'])
        net.load_state_dict(state)
        self.net=quantize_model(net) if q8 else net.eval()
        self.clear()
    def clear(self):
        self.mean=torch.zeros(self.net.rank)
        self.precision=torch.eye(self.net.rank)
        self.seen=set()
    @torch.inference_mode()
    def record(self,graph):
        """Capture only the predictive moments needed for a later update."""
        a,x=atoms(graph)
        x=torch.from_numpy(x[None,:])
        c=torch.from_numpy(a.sum(0,keepdims=True))
        mu,v,sigma,*_=self.net.components(x,c)
        return dict(graph=sha(graph.binary()),mu=float(mu[0]),h=v[0].tolist(),noise=float(sigma[0]))

    def observe(self,graph,area):
        self.receive(self.record(graph),area)

    @torch.inference_mode()
    def receive(self,record,area):
        """Supply a verified outcome of one previous program, once."""
        if not 0.<area<1.e8 or not math.isfinite(area):raise ValueError('area observation')
        key=record['graph']
        if key in self.seen:return
        mu=torch.tensor([record['mu']]);v=torch.tensor([record['h']]);sigma=torch.tensor([record['noise']])
        if (v.shape!=(1,self.net.rank) or not torch.isfinite(v).all() or
                not .01<float(sigma[0])<.25 or not -10.<float(mu[0])<24.):
            raise ValueError('invalid predictor record')
        phi=v[0];scale=sigma[0].square()
        resid=(math.log(area)-mu[0]).clamp(-1.,1.)
        right=self.precision@self.mean+phi*resid/scale
        self.precision=self.precision+torch.outer(phi,phi)/scale
        self.mean=torch.linalg.solve(self.precision,right)
        if not torch.isfinite(self.mean).all():raise ArithmeticError('invalid posterior')
        self.seen.add(key)

    @torch.inference_mode()
    def estimate(self,graphs):
        if not graphs:return []
        basis,features=zip(*(atoms(g) for g in graphs))
        x=torch.from_numpy(np.stack(features))
        c=torch.from_numpy(np.stack([a.sum(0) for a in basis]))
        mu,h,sigma,delay,mult,channel=self.net.components(x,c)
        mu=mu+h@self.mean
        area=torch.exp(mu)
        variance=sigma.square()+(h*torch.linalg.solve(self.precision,h.T).T).sum(-1)
        weights=mult*torch.exp((channel@self.mean).clamp(-1.,1.))
        charges=[]
        for a,price,w in zip(basis,area,weights):
            raw=torch.from_numpy(a)@w
            adjusted=raw*(price/raw.sum())
            if not torch.all(torch.isfinite(adjusted)) or not torch.all(adjusted>=0):
                raise ArithmeticError('numerical cost')
            charges.append(adjusted.numpy())
        return list(zip(area.tolist(),delay.tolist(),charges,variance.sqrt().tolist()))
    def batch(self,graphs):return [x[:3] for x in self.estimate(graphs)]
    def __call__(self,g):return self.batch([g])[0]
