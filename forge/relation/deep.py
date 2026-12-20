"""Condition a joint Boolean program generator through all 22 TinyLlama layers.

Each complete circuit needs one short transformer pass. Only the small gate
network and low-rank updates train. The embedding table, full-precision
attention and MLP tensors stay frozen. A static and a graph-summary-only
arm isolate the effect of conditioning and the pretraining.
"""
from pathlib import Path
import sys,math,hashlib
from prior import ROOT,version,profile,encode,address,load_model
from package import quantize_model,read,store
sys.path.append(str(ROOT/'backbone'))
from llama import Backbone,block,angles,norm,REV,SHA
from circuit import IDS
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def code():
    return hashlib.sha256(version().encode()+Path(__file__).read_bytes()+
            (ROOT/'backbone/llama.py').read_bytes()+(ROOT/'backbone/circuit.py').read_bytes()).hexdigest()

# Input and output widths in the public TinyLlama v1.0 chat release.
TARGETS={'self_attn.q_proj':(2048,2048),'self_attn.v_proj':(2048,256),'mlp.down_proj':(5632,2048)}
class LowRank(nn.Module):
    def __init__(self,rank):
        super().__init__()
        self.a=nn.ParameterDict()
        self.b=nn.ParameterDict()
        for key,(inp,out) in TARGETS.items():
            tag=key.split('.')[-1]
            self.a[tag]=nn.Parameter(torch.empty(rank,inp))
            self.b[tag]=nn.Parameter(torch.zeros(out,rank))
            nn.init.normal_(self.a[tag],std=1/math.sqrt(inp))
        self.gain=1/math.sqrt(rank)
    def forward(self,name,x):
        if name not in TARGETS:return 0
        key=name.split('.')[-1]
        return F.linear(F.linear(x,self.a[key]),self.b[key])*self.gain

class Network(nn.Module):
    def __init__(self,mode='deep',rank=4,h=32):
        super().__init__()
        if mode not in ('deep','fixed','local','off') or not 1<=rank<=32 or not 8<=h<=128:raise ValueError('config')
        self.mode=mode
        self.context=mode in ('fixed','deep')
        self.register_buffer('center',torch.zeros(3,18))
        self.register_buffer('spread',torch.ones(3,18))
        self.register_buffer('average',torch.zeros(52))
        self.register_buffer('sigma',torch.ones(52))
        self.trunk=nn.Sequential(nn.Linear(52,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.output=nn.Linear(h,1)
        if mode!='off':
            self.control=nn.Linear(2048 if self.context else 54,h,bias=False)
            self.readout=nn.Sequential(nn.Tanh(),nn.Linear(h,h,bias=False))
        if mode=='deep':self.adapters=nn.ModuleList([LowRank(rank) for _ in range(22)])
    def transformer(self,context,backbone,remove):
        if backbone is None or len(backbone.layers)!=22:raise ValueError('missing backbone')
        # The same 4 soft tokens are used for frozen and adapted controls.
        # Only aggregate, unordered local specifications enter these tokens.
        features=F.normalize(context,dim=-1)
        e=backbone.embedding[IDS].float()
        signal=features@e[1:19]
        seq=torch.cat([(e[0].expand(len(context),1,-1)),signal],dim=1)
        angle=angles(seq.size(1))
        for k,weights in enumerate(backbone.layers):
            hook=self.adapters[k] if self.mode=='deep' and not remove else None
            seq=block(seq,weights,angle,hook)
        return F.layer_norm(norm(seq[:,-1],backbone.end),(2048,))

    def condition(self,context,backbone,remove=False,off=False):
        if self.mode=='off' or off:return None
        x=((context-self.center)/self.spread).clamp(-5,5)
        z=self.transformer(x,backbone,remove) if self.context else x.flatten(1)
        y=self.control(z)
        return self.readout(F.layer_norm(y,(y.size(-1),)))

    def score(self,features,index,context):
        f=features.float()
        h=self.trunk(((f[:,1:]-self.average)/self.sigma).clamp(-8,8))
        delta=self.output(h).flatten()
        if context is not None:delta=delta+(h*context[index]).sum(-1)/math.sqrt(h.size(1))
        return f[:,0]+6.*torch.tanh(delta/6.)

class Policy:
    def __init__(self,weights,decoder,backbone=None,*,quantized=False,remove=False,off=False,shuffle=False):
        meta,w=read(weights)
        if meta.get('kind')!='conditional-rel-v1' or meta.get('code')!=code():raise ValueError('relation model')
        if meta['decoder']!=hashlib.sha256(Path(decoder).read_bytes()).hexdigest():raise ValueError('gate model')
        net=Network(**meta['config'])
        net.load_state_dict(w)
        self.decoder=load_model(str(decoder))
        self.net=net.eval()
        self.backbone=None
        if net.context and not off:
            if meta.get('backbone')!=REV:raise ValueError('backbone configuration')
            if backbone is None:raise ValueError('provide pinned TinyLlama')
            self.backbone=backbone if isinstance(backbone,Backbone) else Backbone(Path(backbone),quantized)
        if quantized:
            self.net=quantize_model(net)
            self.decoder=quantize_model(self.decoder)
        self.remove=remove;self.off=off
        self.context=None
        self.ready=False
    @torch.inference_mode()
    def begin(self,problems,alternate=None):
        if self.net.mode=='off' or self.off:
            self.context=None
        else:
            x=profile(problems) if alternate is None else alternate
            self.context=self.net.condition(torch.from_numpy(x[None]),self.backbone,self.remove,self.off)
        self.ready=True
    @torch.inference_mode()
    def predict(self,batch):
        if not self.ready:raise ValueError('supply the circuit profile')
        a=encode(batch,self.decoder)
        b,m,h=a.shape
        z=self.net.score(torch.from_numpy(a.reshape(-1,h)),torch.zeros(b*m,dtype=torch.long),self.context)
        n=len(batch[0][0])
        out=torch.full((b,5*n*n),-1.e4)
        out[:,address(n)]=z.reshape(b,m)
        return out.log_softmax(1).numpy()

