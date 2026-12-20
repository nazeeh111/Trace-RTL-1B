"""Learn a circuit-specific action residual on top of frozen operand logits."""
from set_encoder import contextualize,signature,tag,torch,F,SHA
from operand import Policy as Scratch,indices,PURE,fingerprint
from prior import address,encode
from package import read,quantize_model,sha
from torch import nn
from pathlib import Path
from collections import defaultdict
import numpy as np
import hashlib
KIND='conditioned-operands-v1'

def code():
    return hashlib.sha256(Path(__file__).read_bytes()+signature().encode()+fingerprint().encode()).hexdigest()

def links(batch,max_inputs):
    # Route a newly made divisor back to the original inputs by squared
    # correlation. Pure parity signals receive the mean context.
    n=len(batch[0][0])
    x=np.zeros((len(batch),n,max_inputs),np.float32)
    for i,(live,p) in enumerate(batch):
        m=p.mask.bit_count()
        k=len(p.inputs)
        if k>max_inputs or len(live)!=n:raise ValueError('size')
        for j,s in enumerate(live):
            if s in p.inputs:x[i,j,p.inputs.index(s)]=1.
            else:
                row=[(1.-2.*(s^w).bit_count()/m)**2 for w in p.inputs]
                total=sum(row)
                x[i,j,:k]=[a/total for a in row] if total else 1./k
    return torch.from_numpy(x)

class Adapter(nn.Module):
    def __init__(self,width=32,mode='set'):
        super().__init__()
        if mode not in ('set','embedding','off') or not 8<=width<=128:raise ValueError('settings')
        self.mode=mode
        self.encode=nn.Sequential(nn.Linear(2048,width),nn.LayerNorm(width),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(len(PURE),width),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(4*width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
    def forward(self,x,z,h,link,n,mask=False):
        u=self.encode(h.float())
        effect=link@u
        if mask or self.mode=='off':effect=torch.zeros_like(effect)
        left,right,xor,_=indices(n,x.device)
        def signal(index):
            value=effect[:,index//2]
            sign=1.-2.*(index%2).float()
            return value*torch.where(xor,torch.ones_like(sign),sign)[None,:,None]
        a,b=signal(left),signal(right)
        q=self.local(x.float())
        v=torch.cat([q,.5*(a+b),(a-b).abs(),a*b],-1)
        return z+3.5*torch.tanh(self.mix(v).squeeze(-1)/3.5)

@torch.no_grad()
def features(batch,model):
    n=len(batch[0][0])
    x=torch.from_numpy(encode(batch,model.decoder))
    z=model.net(x,n)
    f=((x.index_select(-1,model.net.columns)-model.net.mu)/model.net.sigma).clamp(-8,8)
    if f.size(-1)!=len(PURE):raise ValueError('scratch policy required')
    return f,z

class Policy:
    def __init__(self,weights,scratch,backbone=None,*,mode='normal',q8=False,cache=None):
        if mode not in ('normal','remove','shuffle','mask','permute'):raise ValueError('ablation')
        meta,state=read(weights)
        if meta.get('kind')!=KIND or meta.get('code')!=code() or meta.get('backbone')!=SHA:
            raise ValueError('conditioned model')
        if meta['scratch']!=sha(scratch):raise ValueError('wrong operand model')
        self.scratch=Scratch(scratch,q8=q8)
        self.net=Adapter(**meta['config'])
        self.net.load_state_dict(state)
        self.net=quantize_model(self.net) if q8 else self.net.eval()
        self.mode=mode
        self.backbone=backbone
        self.cache=cache
        self.context={}
        self.index=int(self.net.mode=='set')
        self.tokens=0
    @torch.inference_mode()
    def begin(self,problems):
        self.context.clear()
        by_size=defaultdict(list)
        for p in dict.fromkeys(problems):
            by_size[len(p.inputs)].append(p)
        for n,rows in sorted(by_size.items()):
            for i in range(0,len(rows),64):
                group=rows[i:i+64]
                if self.mode in ('remove','mask') or self.net.mode=='off':
                    h=torch.zeros(len(group),n,2048)
                elif self.cache is None:
                    if self.backbone is None:raise ValueError('missing pretrained transformer')
                    h=contextualize(group,self.backbone)[:,:,self.index].half().float()
                    self.tokens+=n*len(group)
                else:
                    from set_cache import read as cached
                    h=torch.stack([cached(self.cache,p)[:,self.index] for p in group])
                if self.mode=='shuffle':h=h.roll(1,0)
                if self.mode=='permute':h=h.roll(1,1)
                self.context.update(zip(group,h,strict=True))
    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        if self.mode=='remove':return self.scratch.predict(batch)
        x,z=features(batch,self.scratch)
        values=[self.context[p] for live,p in batch]
        h=nn.utils.rnn.pad_sequence(values,batch_first=True)
        logits=self.net(x,z,h,links(batch,h.size(1)),n,self.mode=='mask')
        if not torch.isfinite(logits).all():raise ArithmeticError('proposal instability')
        out=torch.full((len(batch),5*n*n),-1.e4)
        out[:,address(n)]=logits
        return out.log_softmax(1).numpy()
