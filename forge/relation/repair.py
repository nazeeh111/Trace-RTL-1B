"""Separate short continuations from longer ones without seeing a witness.

A shared error encoder describes competing first gates. A state head
predicts whether two, three or more instructions are needed. The output
distribution marginalizes over the predicted distance, returning to the
unchanged trunk for problems outside the teacher's horizon.
"""
from mismatch import signature as features,distance,Path,torch,np,address,encode,Empty,PURE
from torch import nn
from package import read,quantize_model,sha
import hashlib

KIND='bounded-error-mixture-v1'
WIDTH=len(PURE)+28
def signature():
    return hashlib.sha256(Path(__file__).read_bytes()+features().encode()).hexdigest()

def observed(logprob,labels):
    # Classes are exactly 2, exactly 3, and longer than 3. Unresolved
    # cases at horizon two carry no information about the 3/long split.
    d,h=labels[:,0],labels[:,1]
    target=torch.where(d<0,2,d-2).long()
    return torch.where((d<0)&(h==2),logprob[:,1:].logsumexp(1),
                       logprob.gather(1,target[:,None]).squeeze(1))

def policy_scores(x):
    return x[..., -1].float().log_softmax(1)

class Net(nn.Module):
    def __init__(self,width=48,method='reach'):
        super().__init__()
        if method not in ('reach','direct','prior','alone','origin','branch') or not 8<=width<=256:
            raise ValueError('network configuration')
        self.method=method
        self.register_buffer('center',torch.zeros(WIDTH))
        self.register_buffer('spread',torch.ones(WIDTH))
        self.embed=nn.Sequential(nn.Linear(WIDTH+2,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.state=nn.Sequential(nn.Linear(3*width,width),nn.LayerNorm(width),nn.SiLU())
        self.goal=nn.Linear(width,3)
        self.action=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,2))
    def normalize(self,x):
        data=x[:,:WIDTH].float()
        self.center.copy_(data.mean(0))
        self.spread.copy_(data.std(0,unbiased=False).clamp_min(.035))
    def forward(self,x,hide=False):
        prior=policy_scores(x)
        if self.method=='alone':prior=torch.zeros_like(prior).log_softmax(1)
        raw=((x[...,:WIDTH].float()-self.center)/self.spread).clamp(-7.,7.)
        if self.method=='prior' or hide:
            raw=torch.cat((raw[...,:len(PURE)],torch.zeros_like(raw[...,len(PURE):])),-1)
        prob=prior.exp().unsqueeze(-1)
        h=self.embed(torch.cat((raw,prior.clamp_min(-16.).unsqueeze(-1)*.25,prob),-1))
        state=self.state(torch.cat((h.amax(1),h.mean(1),(prob*h).sum(1)),1))
        logq=self.goal(state).log_softmax(1)
        context=state[:,None,:].expand_as(h)
        delta=self.action(torch.cat((h,context),-1))
        experts=(prior.unsqueeze(-1)+10*torch.tanh(delta*.1)).log_softmax(1)
        if self.method=='direct':
            # Same encoder and action computation, no upper-bound gate.
            experts=experts[:,:,:1].expand_as(experts)
            logits=experts[:,:,0]
        else:
            logits=(torch.cat((experts,prior.unsqueeze(-1)),2)+logq[:,None,:]).logsumexp(2)
        return logits,logq,experts

class Policy:
    def __init__(self,path,model,*,int8=False,hide=False):
        info,w=read(path)
        if info['kind']!=KIND or info['features']!=signature():raise ValueError('reachability checkpoint')
        if not hasattr(model,'logits') and not isinstance(getattr(model,'decoder',None),Empty):
            raise ValueError('requires a scratch circuit model')
        m=Net(**info['config'])
        m.load_state_dict(w)
        self.net=quantize_model(m) if int8 else m.eval()
        self.model=model
        self.hide=hide
        self.info=info
    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        x=torch.from_numpy(encode(batch,Empty()))
        z=self.model.logits(x,n) if hasattr(self.model,'logits') else self.model.net(x,n)
        d=torch.from_numpy(distance(batch))
        data=torch.cat([x[...,PURE],d,z.unsqueeze(-1)],-1)
        logits,_,_=self.net(data,self.hide)
        if not torch.isfinite(logits).all():raise ArithmeticError('non-finite scores')
        out=torch.full((len(batch),5*n*n),-1.e4)
        out[:,address(n)]=logits
        return out.numpy()
