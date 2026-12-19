"""Decode new gates under a bounded beam, with bit-exact functional completion."""
from dataclasses import dataclass
import math
from itertools import combinations
from stream import *
from network import *

def load_model(path,threads=1):
    if isinstance(path,str) and path.startswith('compact:'):
        return ('compact',load_model(path[8:],threads))
    torch.set_num_threads(threads)
    if path in ('error','random','entropy','fold'):return path
    if str(path).endswith(".safetensors"):
        from package import restore
        return restore(path)
    p=torch.load(path,map_location='cpu',weights_only=True)
    net=Builder(**p['config'])
    net.load_state_dict(p['weights'])
    return net.eval()

def pack(rows,length):
    return np.frombuffer(b''.join(int(x).to_bytes(length*8,'little') for x in rows),dtype='<u8').reshape(-1,length)
def simulate(op,a,b,m):
    if op==4:return (a^b)&m
    return (~a if op&1 else a)&(~b if op&2 else b)&m

@dataclass(frozen=True)
class Task:
    leaves:tuple
    target:int
    care:int
    budget:int
    def __post_init__(self):
        if not self.care or len(self.leaves)+self.budget>24:raise ValueError('invalid bounded task')

@dataclass
class State:
    task:int
    signals:tuple
    program:tuple
    logp:float

def key(a,m):return min(a,a^m)
def complete(s,t,finish=False):
    x=s.signals
    y=t.target & t.care
    m=t.care
    if not s.program:
        if y in (m,0):return ((),-1,int(y==m))
        for i,a in enumerate(x):
            if a==y or m^a==y:return ((),i,int(a!=y))
    # Every earlier pair was already checked in its parent.
    for j in ([len(x)-1] if s.program else range(1,len(x))):
        b=x[j]
        for i in range(j):
            a=x[i]
            for k,z in enumerate((a&b,b&~a,a&~b,m&~(a|b),a^b)):
                if z==y or m^z==y:
                    return (s.program+((i,j,k),),len(x),int(z!=y))
    return None

def verify(t,sol):
    prog,root,inv=sol
    vals=[a&t.care for a in t.leaves]
    if len(prog)>t.budget:return False
    for i,j,k in prog:
        if not (0<=i<j<len(vals) and 0<=k<5):return False
        vals.append(simulate(k,vals[i],vals[j],t.care))
    got=0 if root<0 else vals[root]
    return (got^(t.care if inv else 0)^t.target)&t.care==0

def entropy_score(x):
    bins=x[...,:8].unflatten(-1,(4,2))
    yes=torch.cat([bins[:,:,:,[3,2,1,0]],(bins[:,:,:,1]+bins[:,:,:,2]).unsqueeze(-2)],-2)
    p=torch.stack([yes,bins.sum(-2,keepdim=True)-yes],-2)
    mi=(p*(p.clamp_min(1e-10).log()-p.sum(-1,keepdim=True).clamp_min(1e-10).log())).sum((-1,-2))
    return (mi*16).masked_fill(torch.ones(mi.size(1),mi.size(1),dtype=torch.bool).tril()[None,:,:,None],-1e4).flatten(1)

def fold_score(x):
    # Classical disjoint-support decomposition heuristic. Prefer a gate
    # when the other inputs together with its output still determine y.
    good=x[...,24:29];bad=x[...,29:34]
    partial=x[...,34:39]
    other=partial.transpose(1,2)[:,:,:,[0,2,1,3,4]]
    s=(12*good-18*bad-4*(partial+other)).flatten(1)+.20*entropy_score(x)
    n=x.size(1)
    return s.view(x.size(0),n,n,5).masked_fill(torch.ones(n,n,dtype=torch.bool).tril()[None,:,:,None],-1e4).flatten(1)

@torch.inference_mode()
def scores(states,tasks,model,rng,chunk=96):
    n=len(states[0].signals)
    length=max((tasks[s.task].care.bit_length()+63)//64 for s in states)
    if model=='random':
        out=rng.random((len(states),n,n,5))
        out[:,*np.tril_indices(n),:]=-1e4
        return out.reshape(len(states),-1)
    f=(40 if model=="fold" else 16) if isinstance(model,str) else model.input.in_features
    res=[]
    for i in range(0,len(states),chunk):
        ss=states[i:i+chunk]
        x=pack((z for s in ss for z in s.signals),length).reshape(len(ss),n,length)
        y=pack((tasks[s.task].target&tasks[s.task].care for s in ss),length)
        c=pack((tasks[s.task].care for s in ss),length)
        net=small_oracle if model=='error' else entropy_score if model=='entropy' else fold_score if model=='fold' else model
        logits=net(torch.from_numpy(features(x,y,c,f)))
        res.append(logits.log_softmax(1).numpy())
    return np.concatenate(res)

def decode(tasks,model,beam=4,seed=19):
    if isinstance(model,tuple) and model[0]=='compact':
        from frontier import compact
        return compact(tasks,model[1],beam,seed)
    rng=np.random.default_rng(seed)
    answers=[None]*len(tasks)
    states=[State(i,tuple(a&t.care for a in t.leaves),(),0.) for i,t in enumerate(tasks)]
    expanded=0
    while states:
        groups={}
        for s in states:
            t=tasks[s.task]
            if answers[s.task] is not None:continue
            sol=complete(s,t)
            if sol is not None and verify(t,sol):
                answers[s.task]=sol
            elif len(s.program)+1<t.budget:
                groups.setdefault(len(s.signals),[]).append(s)
        states=[]
        for n,pool in groups.items():
            ss=[s for s in pool if answers[s.task] is None]
            if not ss:continue
            pred=scores(ss,tasks,model,rng)
            expanded+=len(ss)
            buckets={}
            for s,dist in zip(ss,pred):
                m=tasks[s.task].care
                x=s.signals
                used={0,*(key(a,m) for a in x)}
                dst=buckets.setdefault(s.task,{})
                count=0
                for z in np.argsort(-dist,kind='stable'):
                    if dist[z]<=-1000:break
                    ij,op=divmod(int(z),5)
                    i,j=divmod(ij,n)
                    v=simulate(op,x[i],x[j],m)
                    token=key(v,m)
                    if token in used:continue
                    ident=frozenset(used|{token})
                    value=s.logp+float(dist[z])
                    if ident not in dst or dst[ident].logp<value:
                        dst[ident]=State(s.task,x+(v,),s.program+((i,j,op),),value)
                    count+=1
                    if count>=beam+2:break
            for bucket in buckets.values():
                states.extend(sorted(bucket.values(),key=lambda s:-s.logp)[:beam])
    return answers,expanded
