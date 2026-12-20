"""Predict how mapped cost will change across functionally aligned programs."""
from contrast import describe,version,np,Path,sha
from package import read,quantize_model
import torch
from torch import nn

KIND='aligned-demand-v1'
def signature():
    return sha(Path(__file__).read_bytes()+version().encode())

class Price(nn.Module):
    def __init__(self,width=64,mode='joint'):
        super().__init__()
        if mode not in ('joint','collapsed','private','regression','shuffle') or not 12<=width<=192:
            raise ValueError('price model')
        self.mode=mode
        self.register_buffer('center',torch.zeros(250))
        self.register_buffer('spread',torch.ones(250))
        self.first=nn.Sequential(nn.Linear(322,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.context=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.LayerNorm(width))
        self.adjust=nn.Linear(width,72)
        self.arrival=nn.Linear(width,1)
        self.shift=nn.Linear(width,1)
    def calibrate(self,x):
        self.center.copy_(x.mean(0))
        self.spread.copy_(x.std(0).clamp_min(.035))
    def forward(self,x,basis,mask=False):
        ignore=mask or self.mode=='collapsed'
        b=basis
        if ignore:
            b=b.sum(-2,keepdim=True).expand_as(b)/3.
        scale=b.sum((-2,-1)).clamp_min(.5)
        fraction=b.flatten(-2)/scale.unsqueeze(-1)
        h=self.first(torch.cat((((x-self.center)/self.spread).clamp(-8.,8.),6*fraction),-1))
        if self.mode=='private':
            avg=torch.zeros_like(h)
            delta=avg
        else:
            avg=h.mean(1,keepdim=True).expand_as(h)
            delta=h-avg
        z=self.context(torch.cat((h,avg,delta),-1))
        weight=self.adjust(z).reshape_as(b)
        # Common-class prices change together. A bounded program-specific
        # term can redistribute charges across programs of the same root.
        shift=self.shift(z).squeeze(-1)
        weight=torch.exp(1.45*torch.tanh(.58*weight)+.32*torch.tanh(shift[...,None,None]))
        if ignore:weight=weight.mean(-2,keepdim=True).expand_as(weight)
        classes=(basis*weight).sum(-1)
        area=classes.sum(-1)
        delay=.06+.057*torch.expm1(x[...,1])*torch.exp(torch.tanh(self.arrival(z).squeeze(-1)*.65))
        return area,delay,classes,weight

class Score:
    """Price a batch of equivalent proposals and return node charges for extraction."""
    def __init__(self,path,q8=False,mask=False):
        meta,state=read(path)
        if meta.get('kind')!=KIND or meta['features']!=signature():raise ValueError('cohort checkpoint')
        net=Price(**meta['config'])
        net.load_state_dict(state)
        self.net=quantize_model(net) if q8 else net.eval()
        self.mask=mask

    @torch.inference_mode()
    def batch(self,graphs):
        if not graphs:return []
        data,_=describe(graphs)
        x,c=[torch.from_numpy(np.stack([example[i] for example in data]))[None] for i in (0,1)]
        a,d,_,w=self.net(x,c,mask=self.mask)
        results=[]
        for (_,_,values,z),area,delay,mult in zip(data,a[0].tolist(),d[0].tolist(),w[0].numpy(),strict=True):
            price=(values*(z@mult)).sum(1)
            if not 0<area<1.e8 or not 0<delay<1.e5 or not np.isclose(price.sum(),area,rtol=1.e-5):
                raise ArithmeticError('price conservation')
            results.append((area,delay,price))
        return results

    def __call__(self,g):return self.batch([g])[0]
