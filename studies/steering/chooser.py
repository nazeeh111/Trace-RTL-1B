"""Score alternative steering operations by messages through shared controls.

No control position or template name enters a neural feature. The incidence
matrices distinguish absorbed and updated controls. Sibling operations
exchange messages only via the corresponding roles and a symmetric mean.
"""
from factors import signature,DIM,normalized,expand,plain
from routing import Path,FORGE,sha,sys,lru_cache,np,actions,check
import torch
from torch import nn
import torch.nn.functional as F
sys.path.append(str(FORGE/'recover'))
from package import store,read,quantized,dynamic,replace,sha as file_sha

KIND='steering-quotient-v1'


def fingerprint():
    return sha(Path(__file__).read_bytes()+(FORGE/'recover/package.py').read_bytes()+signature().encode())


@lru_cache(None)
@torch.inference_mode(False)
def incidence(n,lift):
    steps=actions(n) if lift else plain(n)
    matrix=torch.tensor([[[mask>>i&1 for i in range(n)] for mask in a] for a in steps],dtype=torch.float32)
    consumed,updated=matrix.unbind(1)
    # Sender and receiver use the same normalization for every permutation.
    def row(x):return x/x.sum(1,keepdim=True).clamp_min(1)
    return ((row(consumed),row(consumed.T)),(row(updated),row(updated.T)))


class Pass(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.mix=nn.Sequential(nn.Linear(6*h,h),nn.SiLU(),nn.Linear(h,h))
        self.norm=nn.LayerNorm(h)

    def forward(self,x,links):
        (a,b),(c,d)=links
        send=b@x
        other=d@x
        z=torch.cat([x,a@send,a@other,c@send,c@other,x.mean(1,keepdim=True).expand_as(x)],-1)
        return self.norm(x+self.mix(z))


class Choice(nn.Module):
    def __init__(self,width=48,rounds=2,mask=False):
        super().__init__()
        check(8<=width<=256 and rounds in (0,1,2,3) and type(mask)==bool,'architecture')
        self.cfg=dict(width=width,rounds=rounds,mask=mask)
        h=width
        keep=torch.ones(DIM)
        if mask:
            keep[:4]=0
            keep[25:28]=0
        self.register_buffer('inputs',keep)
        self.project=nn.Sequential(nn.Linear(DIM,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h))
        self.steps=nn.ModuleList(Pass(h) for _ in range(rounds))
        self.final=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,2))

    def forward(self,x,n,lift):
        z=self.project(x*self.inputs)
        links=incidence(n,lift)
        for layer in self.steps:z=layer(z,links)
        # Positive scores are attractive. The second head predicts log1p cost.
        a,b=self.final(z).unbind(-1)
        return a,b


def save(net,path,meta,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind=KIND,structure=fingerprint(),network=net.cfg,training=meta,
                                 precision='int8' if int8 else 'float32'))


def restore(path):
    info,state=read(path)
    check(info['kind']==KIND and info['structure']==fingerprint(),'unrecognized choice network')
    net=Choice(**info['network'])
    check(torch.equal(state['inputs'],net.inputs) and all(torch.isfinite(a).all() for a in state.values()),
          'invalid parameters')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for name,v in edits.items():replace(net,name,v)
    return net.eval(),info


@torch.inference_mode()
def decide(net,rows,lift):
    n=len(rows).bit_length()-1
    opts=expand(rows,None if lift else plain(n))
    x=torch.from_numpy(normalized(opts.x))[None]
    a,b=net(x,n,lift)
    check(torch.isfinite(a).all() and torch.isfinite(b).all(),'nonfinite prediction')
    return opts,a[0].tolist(),b[0].tolist()


def decode(net,t,lift=True,start=0):
    """One program, with optional forced alternative at the first split."""
    plan=[]
    cost=visits=0
    rows=t.data
    while len(rows)>1:
        opts,a,_=decide(net,rows,lift)
        index=sorted(range(len(a)),key=a.__getitem__,reverse=True)[start if not plan else 0]
        plan.append(opts.moves[index])
        cost+=float(opts.x[index,0])
        rows=opts.children[index]
        visits+=len(opts.moves)
    return cost,tuple(plan),visits
