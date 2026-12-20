"""Action residuals from signed triangles in a graph of candidate gates.

An edge is a prospective instruction, not a wire of the source. Messages
to (a,b) sum over third literals c. Equal signs on c and opposite signs
on c have separate channels. No optimum labels enter inference.
"""
from operand import (fingerprint,PURE,Empty,encode,address,indices,torch,np,
                     nn,Path,lru_cache,read,quantize_model)
from package import sha
import hashlib
KIND='triangle-gate-residual-v1'

def signature():
    return hashlib.sha256(Path(__file__).read_bytes()+fingerprint().encode()).hexdigest()

@lru_cache(maxsize=32)
@torch.inference_mode(False)
def matrix(n):
    if not 2<=n<=20:raise ValueError('arity')
    edge=torch.zeros(2*n,2*n,dtype=torch.long)
    xor=edge.clone()
    m=0
    for i in range(n):
        for j in range(i+1,n):
            for k in range(4):
                a=2*i+k%2;b=2*j+k//2
                edge[a,b]=edge[b,a]=m+k+1
                xor[a,b]=xor[b,a]=m+5
            m+=5
    if (edge>0).sum()!=4*n*(n-1):raise ArithmeticError('action map')
    return edge,xor

def triangles(h,n):
    b,a,w=h.shape
    if w%2 or a!=5*n*(n-1)//2:raise ValueError('pair dimension')
    width=w//2
    edge,xor=matrix(n)
    # Operator-specific projections share the same literal axes.
    z=torch.cat((h.new_zeros(b,1,w),h),1)
    z=(z[:,edge,:width]+z[:,xor,width:]).permute(0,3,1,2).tanh()
    u=z.flatten(0,1)
    inv=u.reshape(-1,2*n,n,2).flip(-1).reshape_as(u)
    same=torch.bmm(u,u.transpose(1,2))
    diff=torch.bmm(u,inv.transpose(1,2))
    context=torch.cat((same,diff),dim=0).reshape(2,b,width,2*n,2*n)
    context=context.permute(1,3,4,0,2).flatten(3)/max(2*(n-2),1)
    lhs,rhs,parity,_=indices(n,h.device)
    if torch.is_grad_enabled() and lhs.is_inference():
        lhs,rhs,parity=(k.clone() for k in (lhs,rhs,parity))
    # A projected XOR is invariant to inversion of either endpoint
    # because the output complement is available without another gate.
    selected=context[:,lhs,rhs]
    merged=context.reshape(b,n,2,n,2,w).mean((2,4))
    neutral=merged[:,lhs//2,rhs//2]
    return torch.where(parity[None,:,None],neutral,selected)

class Adjustment(nn.Module):
    def __init__(self,hidden=32,width=8,context=True):
        super().__init__()
        if not 4<=hidden<=256 or not 2<=width<=64:raise ValueError('width')
        self.width=width;self.context=context
        self.register_buffer('mu',torch.zeros(len(PURE)))
        self.register_buffer('sigma',torch.ones(len(PURE)))
        self.local=nn.Sequential(nn.Linear(len(PURE)+1,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.send=nn.Linear(hidden,2*width)
        self.update=nn.Sequential(nn.Linear(hidden+2*width,hidden),nn.SiLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.update[-1].weight);nn.init.zeros_(self.update[-1].bias)
    def calibrate(self,x):
        z=x[:,PURE].float()
        self.mu.copy_(z.mean(0));self.sigma.copy_(z.std(0).clamp_min(.08))
    def forward(self,x,base,n,mask=False):
        z=((x[:,:,PURE].float()-self.mu)/self.sigma).clamp(-8.,8.)
        score=base.float().log_softmax(1).clamp(-24.,0.)/5.
        h=self.local(torch.cat((z,score.unsqueeze(-1)),2))
        v=self.send(h)
        if self.context:
            q=triangles(v,n)
            if mask:q=torch.zeros_like(q)
        else:q=v.tanh()
        delta=self.update(torch.cat((h,q),-1)).squeeze(-1)
        return base.float()+4.*torch.tanh(delta/4.)

class Policy:
    def __init__(self,path,model,*,int8=False,mask=False):
        meta,t=read(path)
        if meta['kind']!=KIND or meta['code']!=signature():raise ValueError('triangle model')
        target=Adjustment(**meta['config'])
        target.load_state_dict(t)
        self.net=quantize_model(target) if int8 else target.eval()
        self.model=model
        # Conditional models and scratch encoders use the same feature
        # convention. There is no duplicated base or external decoder.
        if not hasattr(model,'logits') and not isinstance(getattr(model,'decoder',None),Empty):
            raise ValueError('needs the scratch or conditional operand network')
        self.mask=mask
        self.meta=meta
    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        x=torch.from_numpy(encode(batch,Empty()))
        z=self.model.logits(x,n) if hasattr(self.model,'logits') else self.model.net(x,n)
        score=self.net(x,z,n,self.mask)
        if not torch.isfinite(score).all():raise ArithmeticError('unstable action logits')
        out=torch.full((len(batch),5*n*n),-1.e4)
        out[:,address(n)]=score
        return out.log_softmax(1).numpy()
