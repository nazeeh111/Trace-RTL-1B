"""Autoregressive set policy for exact OR covers on private and shared wires."""
from rectangles import (Path,fingerprint,Matrix,catalog,original,prune,lane,axes,hashlib,math)
from package import read,quantize_model,torch,nn
from functools import lru_cache
from collections import Counter
import numpy as np

KIND='broadcast-cover-policy-v1'
def signature():return hashlib.sha256(Path(__file__).read_bytes()+fingerprint().encode()).hexdigest()

@lru_cache(16384)
def attributes(n,v):
    m,z=axes(n)
    change=[((v&x)^((v&~x)<<(1<<i))).bit_count() for i,x in enumerate(z)]
    return (v.bit_count()/(1<<n),sum(bool(x) for x in change),max(change)/(1<<n),
            sum(change)/(1<<n),float(v in z),float(m^v in z),float(v==m))

def moves(task,prefix):
    """Build the decoder vocabulary using only the target and emitted prefix."""
    polarity,seq=prefix
    if seq and polarity not in (0,1):raise ValueError('phase')
    keys=[];features=[];cells=[];controls=[]
    for inv in ((polarity,) if seq else (0,1)):
        choices=catalog(task,inv)
        if not choices:continue
        cost=0;paid=set()
        target=task.residual(inv)
        rem=target
        for k in seq:
            t=choices[k];paid.add(t.b);rem&=~t.cells;cost+=t.cost
        if not rem:continue
        private=(1<<task.p)
        current=rem.bit_count()
        size=private<<task.c
        seen=joint=0
        for q in choices:
            joint|=seen&q.cells
            seen|=q.cells
        sole=rem&~joint
        for i,q in enumerate(choices):
            contribution=q.cells&rem
            gain=contribution.bit_count()
            if not gain:continue
            fixed=q.fixed if q.b not in paid else 0.
            estimated=q.cost+fixed/task.lanes
            attr=[task.c,task.p,math.log2(task.lanes),inv,len(seq),cost,len(choices),
                  current/size,target.bit_count()/size,current/target.bit_count(),
                  q.cost,fixed,q.fixed,int(q.b in paid),estimated,math.log1p(gain),
                  gain/current,gain/q.cells.bit_count(),float(gain==current),
                  gain/current/estimated,sole.bit_count()/current,(contribution&sole).bit_count()/current,
                  *attributes(task.p,q.d),*attributes(task.c,q.b)]
            keys.append((inv,i))
            cells.append(contribution)
            controls.append(q.b)
            features.append(attr)
    if not keys:return None
    # Two channels transmit messages about competing coverage and
    # common control masks. Opposite output phases cannot be combined.
    n=len(keys)
    edges=np.zeros((2,n,n),np.float32)
    for i in range(n):
        for j in range(i):
            if keys[i][0]!=keys[j][0]:continue
            u,v=cells[i],cells[j]
            e=(u&v).bit_count()/(u|v).bit_count()
            edges[0,i,j]=edges[0,j,i]=e
            a,b=controls[i],controls[j]
            f=float(a==b)+.25*(a&b).bit_count()/(a|b).bit_count()
            edges[1,i,j]=edges[1,j,i]=f
    features=np.asarray(features,dtype=np.float32)
    totals=edges.sum(-1)
    features=np.concatenate((features,totals.T),1)
    edges/=np.maximum(1.,totals[...,None])
    return keys,features,edges

FIELDS=38
def padded(group,k):
    x=np.zeros((len(group),k,FIELDS),dtype=np.float32)
    links=np.zeros((len(group),2,k,k),dtype=np.float32)
    mask=np.zeros((len(group),k),dtype=np.bool_)
    for i,(_,v,e) in enumerate(group):
        n=len(v);x[i,:n]=v
        links[i,:,:n,:n]=e
        mask[i,:n]=True
    return tuple(map(torch.from_numpy,(x,links,mask)))

class Network(nn.Module):
    def __init__(self,hidden=40,mode='physical'):
        super().__init__()
        if mode not in ('physical','local','structure','imitation','shuffle','delay','nominal'):raise ValueError('mode')
        self.mode=mode
        self.register_buffer('center',torch.zeros(FIELDS))
        self.register_buffer('spread',torch.ones(FIELDS))
        self.key=nn.Sequential(nn.Linear(FIELDS,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.message=nn.Sequential(nn.Linear(3*hidden,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU())
        self.readout=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,2))
    def forward(self,x,links,mask):
        action=self.key(((x-self.center)/self.spread).clamp(-6,6))
        if self.mode=='local':links=links*0.
        first,second=links.unbind(dim=1)
        updated=self.message(torch.cat((action,first.bmm(action),second.bmm(action)),2))
        updated=updated+action
        live=mask[...,None]
        maximum=updated.masked_fill(~live,-10000.).amax(1)
        average=(updated*live).sum(1)/live.sum(1).clamp_min(1)
        ctx=self.context(torch.cat((maximum,average),1))
        heads=self.readout(torch.cat((ctx[:,None,:].expand_as(updated),updated),2))
        value,delta=heads.unbind(dim=2)
        score=(value-delta).masked_fill(~mask,-10000.)
        return score.log_softmax(1),delta
    @torch.no_grad()
    def fit(self,sample):
        self.center.copy_(sample.mean(0))
        self.spread.copy_(sample.std(0,unbiased=False).clamp_min(.03))

@torch.inference_mode()
def scores(policy,rows):
    if policy=='uniform':return [np.zeros(len(x)) for k,x,e in rows]
    if policy=='greedy':
        # Marginal exact coverage per unit of estimated program cost.
        return [np.log(np.maximum(1e-9,x[:,19])) for k,x,e in rows]
    k=max(len(x) for _,x,_ in rows)
    x,edges,mask=padded(rows,k)
    raw=policy(x,edges,mask)[0].numpy()
    return [raw[i,:len(q)] for i,(q,_,_) in enumerate(rows)]

def decode(tasks,policy,beam=1,limit=14):
    """Only expand legal instructions. Every answer is checked in full."""
    if not 1<=beam<=8 or not 1<=limit<=32:raise ValueError('search bounds')
    solved=[{} for _ in tasks]
    active=[{(None,()):0.} for _ in tasks]
    calls=Counter()
    for step in range(limit):
        rows=[];refs=[]
        for i,t in enumerate(tasks):
            for prefix,cost in active[i].items():
                opts=moves(t,prefix)
                if opts is None:continue
                rows.append(opts);refs.append((i,prefix,cost))
        if not rows:break
        calls.update(states=len(rows),logits=sum(len(k) for k,x,e in rows))
        nexts=[{} for t in tasks]
        for start in range(0,len(rows),48):
            batch=rows[start:start+48]
            values=scores(policy,batch)
            for j,(v,(keys,x,e)) in enumerate(zip(values,batch,strict=True)):
                idx,(_,seq),prior=refs[start+j]
                t=tasks[idx]
                dist=v-np.logaddexp.reduce(v)
                for pos in np.argsort(-dist,kind='stable')[:beam]:
                    inv,item=keys[int(pos)]
                    child=(inv,tuple(sorted((*seq,item))))
                    score=prior+float(dist[pos])
                    if x[pos,18]>0:
                        ans=prune(child,t)
                        lane(t,ans)
                        merit=score/(step+1)**.65
                        solved[idx][ans]=max(merit,solved[idx].get(ans,-math.inf))
                    else:
                        nexts[idx][child]=max(score,nexts[idx].get(child,-math.inf))
        active=[dict(sorted(m.items(),key=lambda z:-z[1])[:beam]) for m in nexts]
    output=[]
    for t,plans in zip(tasks,solved,strict=True):
        order=sorted(plans,key=lambda p:(-plans[p],p))
        output.append(order)
        calls.update(solved=int(bool(order)),alternatives=len(plans))
    return output,dict(calls)


class Policy:
    def __init__(self,path,*,int8=False,beam=1):
        if str(path) in ('uniform','greedy'):self.model=str(path)
        else:
            info,params=read(path)
            if info['kind']!=KIND or info['features']!=signature():raise ValueError('broadcast policy')
            net=Network(**info['config'])
            net.load_state_dict(params)
            self.model=quantize_model(net) if int8 else net.eval()
        self.beam=beam
        self.statistics=Counter()
    def programs(self,tasks):
        ordered=list(dict.fromkeys(tasks))
        out={}
        for i in range(0,len(ordered),96):
            cases=ordered[i:i+96]
            predictions,calls=decode(cases,self.model,beam=self.beam)
            self.statistics.update(calls)
            for t,v in zip(cases,predictions,strict=True):
                if v:out[t]=v[0]
        self.statistics.update(tasks=len(tasks),matrices=len(ordered))
        return [out.get(t) for t in tasks]

