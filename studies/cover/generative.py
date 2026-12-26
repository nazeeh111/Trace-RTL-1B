"""Predict complete cell programs by passing messages through both literal phases.

The same weights see every gate, consumer and polarity. Adjacent signals
are linked by candidate implementations, including those unused by the
starting map. Model output can change hundreds of gates simultaneously.
"""
from types import SimpleNamespace as NS
from collections import Counter
from actions import HERE,FORGE,areas,Network,INV,np,sys,check,itertools
from cost import Schedule
from lessons import decode
import torch
from torch import nn
from torch.nn import functional as F

KINDS=['input']+[s+'_X1' for s in ('AND2','AND3','AND4','NAND2','NAND3','NAND4',
 'OR2','OR3','OR4','NOR2','NOR3','NOR4','XOR2','XNOR2','MUX2',
 'AOI21','AOI211','AOI22','AOI221','AOI222','OAI21','OAI211','OAI22','OAI221','OAI222','OAI33')]
INDEX={k.encode():i for i,k in enumerate(KINDS)}
D=13
R=14

def assemble(s,names):
    s.gid=np.array([INDEX[name] for name in names],dtype=np.int64)
    use=s.ops[:,3:]
    s.e,s.pos=np.where(np.arange(6)[None,:]<s.ops[:,2:3])
    s.leaf=use[s.e,s.pos].astype(np.int64)
    s.produce=s.owner.astype(np.int64)*2+s.ops[:,0]
    s.outdeg=np.bincount(s.leaf,minlength=2*s.a.n)
    s.indeg=np.bincount(s.produce,minlength=2*s.a.n)
    s.required=np.bincount(s.out,minlength=2*s.a.n)
    s.free=(np.bincount(s.owner,weights=s.ops[:,2],minlength=s.a.n)==0)
    return s

def inputs(a):
    return assemble(Schedule(a),[m.gate.encode() for group in a.choices for m in group])

def recover(blob):
    x=decode(blob)
    s=Schedule.__new__(Schedule)
    for name in ('seed','ops','out','offset','goal','greedy'):setattr(s,name,x[name])
    s.a=NS(n=len(s.seed),count=len(s.ops))
    s.owner=np.repeat(np.arange(s.a.n,dtype=np.int32),np.diff(s.offset))
    s.zero=np.zeros(s.a.count,np.float32)
    s.ranges=np.arange(1,s.a.n)
    return assemble(s,x['gate'])

def prepare(s,plan,supervised=False,delta=True):
    n=s.a.n;count=s.a.count
    base=s.pack(plan)
    value,_,price,refs=s.update(plan)
    seed=s.pack(s.seed)
    phase=s.ops[:,0]
    tail=s.owner.astype(np.int64)
    who=s.produce
    z=np.arange(count)
    signed=np.arange(2*n)
    supply=np.zeros(2*n,dtype=np.float32)
    supply[s.produce[base[1:]]]=1
    live=(refs[2*tail]+refs[2*tail+1])>0
    same=base[tail]==z
    active=np.bincount(s.leaf,weights=(same&live)[s.e],minlength=2*n)
    need=refs>0
    v=np.stack([signed&1,need,need[signed^1],np.log1p(refs),np.log1p(refs[signed^1]),
                 supply,supply*need,s.free[signed//2],s.required>0,s.required[signed^1]>0,
                 np.log1p(s.outdeg)/4,np.log1p(s.indeg)/4,np.log1p(active)/2,
                 np.log1p(s.outdeg[signed^1])/4],axis=1).astype('f')
    # The exact delta is the change in cost after a single edit, or
    # the cost of materializing an additional, presently dormant node.
    raw=price if delta else np.zeros(count,np.int32)
    local=np.minimum.reduceat(raw,s.offset[1:-1])
    rel=raw-local[tail-1]
    x=np.stack([phase,s.ops[:,1]/5,s.ops[:,2]/4,same,live,same&live,
                seed[tail]==z,need[who],need[who^1],np.sign(raw)*np.log1p(abs(raw))/3,
                np.log1p(rel)/3,(raw==0)&delta,(rel==0)&delta],axis=1).astype('f')
    result=dict(x=x,v=v,gid=s.gid,pin=s.leaf,edge=s.e,dst=who,owner=tail,base=base)
    if supervised:
        y,_,_,rr=s.update(s.goal)
        target=s.pack(s.goal)
        count=np.diff(s.offset)
        result.update(best=target,want=(rr>0).astype('f'),now=need.astype('f'),
                      select=((rr[::2]+rr[1::2]>0)&(count>1)).astype('f'))
    return NS(**result),value

def cat(data,supervised=False):
    n=e=0;parts={}
    for a in data:
        for k,val in vars(a).items():
            shift=n if k=='owner' else 2*n if k in ('pin','dst') else e if k in ('base','best','edge') else 0
            parts.setdefault(k,[]).append(val+shift if shift else val)
        n+=len(a.v)//2;e+=len(a.x)
    b=NS(**{k:torch.from_numpy(np.concatenate(v)) for k,v in parts.items()})
    b.size=len(b.v)//2
    b.nout=torch.bincount(b.pin,minlength=len(b.v)).clamp_min_(1).float().rsqrt_()[:,None]
    b.nin=torch.bincount(b.dst,minlength=len(b.v)).clamp_min_(1).float().rsqrt_()[:,None]
    b.arity=torch.bincount(b.edge,minlength=len(b.x)).clamp_min_(1).float().rsqrt_()[:,None]
    return b

def sum_at(value,index,n):
    return value.new_zeros((n,value.size(-1))).index_add_(0,index,value)

def opposite(v):
    return v.view(-1,2,v.size(-1)).flip(1).reshape(v.shape)

class Step(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.proposal=nn.Linear(h*3,h)
        self.offer=nn.Linear(h,h)
        self.price=nn.Linear(h,h)
        self.credit=nn.Linear(h,2)
        self.aggregate=nn.Linear(h*4,h)
        self.normalize=nn.LayerNorm(h)
        self.refresh=nn.LayerNorm(h)

    def forward(self,x,v,g):
        # Each production reads both its pins and its requested output.
        consumers=sum_at(v.index_select(0,g.pin),g.edge,len(x))*g.arity
        joint=torch.cat((x,v.index_select(0,g.dst),consumers),dim=1)
        x=self.normalize(x+F.silu(self.proposal(joint)))
        offer,cost=torch.sigmoid(self.credit(x)).split(1,dim=1)
        producers=sum_at(offer*self.offer(x),g.dst,len(v))*g.nin
        usage=sum_at((cost*self.price(x)).index_select(0,g.edge),g.pin,len(v))*g.nout
        # An inverter changes the use of the opposite phase at the same site.
        v=self.refresh(v+F.silu(self.aggregate(torch.cat((v,opposite(v),producers,usage),dim=1))))
        return x,v

class Policy(nn.Module):
    def __init__(self,h=32,steps=3,model='graph'):
        super().__init__()
        check(model in ['graph','independent','blind','no-cost'],'unknown model')
        self.mode=model
        self.continuous=nn.Linear(D,h)
        self.signed=nn.Linear(R,h)
        self.op=nn.Embedding(len(KINDS),h)
        self.blocks=nn.ModuleList(Step(h) for i in range(steps))
        self.predict=nn.Sequential(nn.Linear(h*2,h),nn.SiLU(),nn.Linear(h,1))
        self.occupancy=nn.Linear(h,1)

    def forward(self,g):
        x=F.silu(self.continuous(g.x)+self.op(g.gid))
        v=F.silu(self.signed(g.v))
        for layer in self.blocks:
            if self.mode=='independent':
                # Same dimensions and output heads. No messages via an
                # alternative implementation or a shared boundary signal.
                pair=torch.cat([x,x,x],1)
                x=layer.normalize(x+F.silu(layer.proposal(pair)))
                v=layer.refresh(v+F.silu(layer.aggregate(torch.cat([v]*4,1))))
            elif self.mode!='blind':x,v=layer(x,v,g)
        score=self.predict(torch.cat((x,v.index_select(0,g.dst)),1))[:,0]
        return score,self.occupancy(v)[:,0]

def objective(s,y,g,ratio=3.):
    pos=g.owner
    maxv=s.detach().new_full((g.size,),-1.e6)
    maxv.scatter_reduce_(0,pos,s.detach(),'amax')
    exp=(s-maxv[pos]).exp()
    lse=maxv+torch.zeros_like(maxv).index_add_(0,pos,exp).clamp_min_(1.e-12).log()
    goal=g.best.long()
    changed=goal!=g.base
    w=g.select*torch.where(changed,ratio,1.)
    normal=w.sum().clamp_min(1.)
    imitation=((lse-s[goal])*w).sum()/normal
    w2=1.+2.*(g.now!=g.want).float()
    occupancy=(F.binary_cross_entropy_with_logits(y,g.want,reduction='none')*w2).mean()
    loss=imitation+.25*occupancy
    hit=s[goal]==maxv
    return loss,torch.stack([imitation.detach(),occupancy.detach(),(hit*g.select).sum(),
                        g.select.sum(),(hit*changed*g.select).sum(),(g.select*changed).sum()])

def decode_scores(s,logits):
    peaks=np.maximum.reduceat(logits,s.offset[1:-1])
    match=(logits==peaks[s.owner-1])
    first=np.minimum.reduceat(np.where(match,np.arange(len(logits)),len(logits)),s.offset[1:-1])
    return np.r_[0,first-s.offset[1:-1]].astype(np.int32)

@torch.inference_mode()
def infer(model,s,sel):
    item,_=prepare(s,sel,delta=model.mode!='no-cost')
    x,w=model(cat([item]))
    scores=x.numpy()
    check(np.isfinite(scores).all(),'invalid policy')
    proposal=decode_scores(s,scores)
    return proposal,scores,w.numpy()
