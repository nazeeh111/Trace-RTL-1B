"""A set-equivariant correction across different sparsity levels.

Separate two reasons for disagreement. Query-dependent reliability
compares whole distributions. Action-dependent adjustments compare
local evidence and the competing gates under each distribution. When
the suffix solver's horizon is likely to have been exceeded, retain
the unadjusted combined prior. No formal witness is a runtime input.
"""
from ensemble_cache import columns,STEMS,stamp,Base,Empty,Path,torch,sha,digest
from repair import observed,WIDTH,distance,encode,address,PURE,nn,read,quantize_model
from collections import Counter

KIND='cross-scale-correction-v1'
def signature():
    return digest(Path(__file__).read_bytes()+stamp().encode()+Path(__file__).with_name('repair.py').read_bytes())

class Arbiter(nn.Module):
    def __init__(self,width=24,method='full'):
        super().__init__()
        if method not in ('full','nosparse','compact','sparse','blend','prior') or not 8<=width<=96:
            raise ValueError('configuration')
        self.method=method
        self.register_buffer('center',torch.zeros(WIDTH))
        self.register_buffer('scale',torch.ones(WIDTH))
        self.embed=nn.Sequential(nn.Linear(WIDTH+9,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.pool=nn.Sequential(nn.Linear(5*width+6,width),nn.LayerNorm(width),nn.SiLU())
        self.readout=nn.Linear(width,7)
        self.delta=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,1))
    def fit(self,x):
        a=x[:,:WIDTH].float()
        self.center.copy_(a.mean(0))
        self.scale.copy_(a.std(0,unbiased=False).clamp_min(.035))
    def forward(self,x,ablation=''):
        if ablation not in ('','off','hide','only','average'):raise ValueError('ablation')
        z=x[...,WIDTH:].float()
        if z.shape[-1]!=3:raise ValueError('sources')
        if self.method=='nosparse' or ablation=='off':z=torch.cat((z[...,:2],z[...,:1]),2)
        if self.method=='sparse':z=z[...,2:].expand_as(z)
        if self.method=='compact' or ablation=='only':z=z[...,1:2].expand_as(z)
        prob=z.softmax(1)
        raw=((x[...,:WIDTH].float()-self.center)/self.scale).clamp(-7.,7.)
        if self.method=='prior' or ablation=='hide':
            raw=torch.cat((raw[...,:len(PURE)],torch.zeros_like(raw[...,len(PURE):])),-1)
        lp=z.log_softmax(1)
        margin=(z-z.amax(1,keepdim=True)).clamp_min(-16.)
        h=self.embed(torch.cat((raw,prob,lp.clamp_min(-16.)*.25,margin*.25),2))
        weighted=torch.bmm(prob.transpose(1,2),h)
        summary=torch.cat((h.amax(1),h.mean(1),weighted.flatten(1),prob.amax(1),-(prob*lp).sum(1)),1)
        context=self.pool(summary)
        out=self.readout(context)
        gate=out[:,:3].log_softmax(1)
        quality=out[:,3:6].log_softmax(1)
        temperature=.45+1.35*out[:,6:].sigmoid()
        prior=(lp+gate[:,None,:]).logsumexp(2)
        refined=prior/temperature
        if self.method!='blend':
            correction=self.delta(torch.cat((h,context[:,None,:].expand_as(h)),2)).squeeze(-1)
            refined=refined+8.*torch.tanh(correction/8.)
        short=refined.log_softmax(1)
        # The classes d=2 and d=3 share the correction, with distinct
        # supervision. A censored d>2 observation covers classes 2 and 3.
        known=quality[:,:2].logsumexp(1,keepdim=True)
        combined=torch.logaddexp(short+known,prior+quality[:,2:3])
        if ablation=='average':
            combined=lp.logsumexp(2).log_softmax(1)
        return combined,quality,short,gate

class Policy:
    def __init__(self,path,model,compact,*,int8=False,ablation=''):
        if not hasattr(model,'offline') or not hasattr(model,'tree'):raise ValueError('requires expert policy')
        info,params=read(path)
        if (info['kind']!=KIND or info['features']!=signature() or
            info['sources'][STEMS[1]]!=sha(compact)):raise ValueError('correction metadata')
        head=Arbiter(**info['config'])
        head.load_state_dict(params)
        self.net=quantize_model(head) if int8 else head.eval()
        self.ablation=ablation
        self.model=model
        self.small=Base(compact,q8=int8)
        self.statistics=Counter()
    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        original=torch.from_numpy(encode(batch,Empty()))
        raw=columns(original[...,PURE])
        big=self.model.logits(raw,n)
        small=self.small.net(raw,n)
        base=self.model.offline(raw,n)
        scores=torch.stack((base,small,big),2)
        values=torch.cat((raw[...,PURE],torch.from_numpy(distance(batch)),scores),2).half().float()
        logits,quality,_,gate=self.net(values,self.ablation)
        if not torch.isfinite(logits).all():raise ArithmeticError('nonfinite correction')
        self.statistics.update(calls=len(batch),sparse_mass=float(gate[:,2].exp().sum()),
            changed=int((logits.argmax(1)!=big.argmax(1)).sum()),
            different=int((logits.argmax(1)!=small.argmax(1)).sum()))
        out=torch.full((len(batch),5*n*n),-1.e4)
        out[:,address(n)]=logits
        return out.numpy()
