"""Differentiable fanout propagation before placement.

Increasing a gate's drive changes the pin capacitance seen by its own
drivers. The next sweep propagates the *expected Liberty capacitance*
of the currently predicted sizes. The model uses real per-pin tables
rather than an unrestricted learned message on that edge. Its outputs
include one categorical marginal per gate and the residual cost of
introduced cells. No decision is a certificate for a routed outcome.
"""
from banks import (Path,sha,json,raw,require,np,random,time,cpu,argparse,Counter,
                   resource,read as parents,restore as values)
from placement_data import (db_open,zlib,fetch,code as observations)
from gauge import torch,nn,F,read,store,quantized,dynamic,replace
from audit import write
from dataclasses import dataclass,fields
from functools import lru_cache
import re,os,math


LIB='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
STRENGTHS=(1,2,3,4,8,16,32)


def code():return sha(Path(__file__).read_bytes()+observations().encode())


def strength(k):return int(k.rsplit('_X',1)[1])


def family(k):return k.rsplit('_X',1)[0]


@lru_cache(1)
def technology():
    src=Path(os.environ['LIB']).read_bytes()
    require(sha(src)==LIB,'wrong cell library')
    price={}
    maximum={}
    cap={}
    for raw_ in src.decode().split('  cell (')[1:]:
        gate=raw_.split(')')[0]
        cost=re.search(r'\barea\s+: ([\d.]+)',raw_)
        if not cost:continue
        price[gate]=float(cost[1])
        for block in raw_.split('\tpin (')[1:]:
            pin=block.split(')')[0]
            a=re.search(r'(?:^|\s)capacitance\s*:\s*([\d.]+)\s*;',block)
            b=re.search(r'(?:^|\s)max_capacitance\s*:\s*([\d.]+)\s*;',block)
            if a:cap[gate,pin]=float(a[1])
            if b:maximum[gate]=float(b[1])
    names=sorted(set(family(k) for k in price))
    return price,maximum,cap,names


@lru_cache(None)
def options(k):
    price,maximum,cap,names=technology()
    return [family(k)+'_X'+str(v) for v in STRENGTHS]


def arr(seq):return torch.as_tensor(seq,dtype=torch.float32)


@dataclass
class Circuit:
    base:object
    edge:object
    loads:object
    ports:object
    legal:object
    area:object
    initial:object
    driver:object
    answer:object
    labels:object


def example(net,side,target=None,bill=None):
    price,maximum,cap,names=technology()
    first,outputs,gates=net['inputs'],net['outputs'],net['gates']
    count=len(gates)
    require(count>0 and side>=32,'measurement')
    nd=count+first
    adjacency=[[] for _ in range(nd)]
    incoming=np.zeros(nd,np.int64)
    pins=np.zeros(nd,np.float32)
    rank=np.zeros(nd,np.int64)
    back=np.zeros(nd,np.int64)
    ax=np.zeros(nd,np.int64)
    ax[:first]=1
    fanout=np.zeros(nd,np.int64)
    loads=[]
    costs=[]
    initial=[]
    edge=[]
    baseline=np.zeros(nd,np.float32)
    legal=[]
    for i in outputs:
        pins[i]+=1
        baseline[i]+=5.
    for n,(k,args) in enumerate(gates,first):
        initial.append(STRENGTHS.index(strength(k)))
        costs.append([price.get(key,0.) for key in options(k)])
        legal.append([key in price for key in options(k)])
        for p,j in args:
            require(0<=j<nd and j!=n,'wire')
            incoming[n]+=1
            adjacency[j].append(n)
            fanout[j]+=1
            baseline[j]+=cap[k,p]
            if j>=first:
                load=[cap[key,p] if key in price else 0. for key in options(k)]
                loads.append(load)
                edge.append([j-first,n-first])
    pending=list(np.flatnonzero(incoming==0))
    for j in pending:
        for n in adjacency[j]:
            rank[n]=max(rank[n],1+rank[j])
            ax[n]=min(8192,ax[n]+ax[j])
            incoming[n]-=1
            if not incoming[n]:pending.append(n)
    require(len(pending)==nd,'cycle')
    for j in reversed(pending):
        if adjacency[j]:back[j]=1+max(back[v] for v in adjacency[j])
    max_depth=max(1,int(rank.max()))
    context=[math.log(count)/8.,first/128.,len(outputs)/128.,side/100.,
              math.log(count*1./(side**2)+1),max_depth/70.]
    base=[]
    driven=[]
    for i,(k,args) in enumerate(gates,first):
        r=maximum[k]
        driven.append(r)
        Q=float(baseline[i])
        # No instance names, output functions, route or placements.
        x=[price[k]/3.,math.log(r)/6.,len(args)/4.,float(k.startswith('BUF')),
             math.log1p(float(fanout[i])),math.log1p(Q),math.log1p(10*Q/r),float(pins[i]),
             rank[i]/max_depth,back[i]/max_depth,math.log1p(int(ax[i]))/8.,
             float(any(v<first for p,v in args)),math.log1p(strength(k))/3.,*context]
        hot=[0.]*len(names)
        hot[names.index(family(k))]=1.
        base.append(x+hot)
    require(len(edge)>0,'empty wiring')
    if target is None:targets=[-1]*count
    else:
        require(len(target)==count,'gate labels')
        targets=[STRENGTHS.index(strength(k)) if k else -1 for k in target]
    row=[0.,0.,0.] if bill is None else bill
    return Circuit(arr(base),torch.tensor(edge).T.contiguous(),arr(loads),arr(5.*pins[first:]),
             torch.tensor(legal),arr(costs),torch.tensor(initial),arr(driven),
             arr(row),torch.tensor(targets))


def inputs(r):
    q=r['physical']
    x=r['local']
    z=q['stages']
    row=[z['electrical']['area'],z['placed']['area'],max(x['leftover'],0.)]
    d=example(x['net'],r['side'],x['truth'],row)
    prim=d.area.gather(1,d.initial[:,None]).sum()
    require(abs(float(prim)-z['padded']['area'])<.01,'wrong source area')
    return d


def pack(circuits):
    lengths=torch.tensor([len(t.base) for t in circuits])
    ids=torch.repeat_interleave(torch.arange(len(circuits)),lengths)
    offsets=torch.cumsum(lengths,0)-lengths
    links=torch.cat([c.edge+offset for c,offset in zip(circuits,offsets,strict=True)],1)
    items={f.name:torch.cat([getattr(c,f.name) for c in circuits],0)
           for f in fields(Circuit) if f.name not in ('edge','answer')}
    return Circuit(**items,edge=links,answer=torch.stack([c.answer for c in circuits])),ids,lengths


def estimate(g,probability):
    src,dst=g.edge
    cap=(g.loads*probability[dst]).sum(-1)
    return g.ports.index_add(0,src,cap)


def total(x,ids,n):return x.new_zeros(n).index_add(0,ids,x)


class Resizer(nn.Module):
    def __init__(self,width=48,rounds=4,view='dynamic'):
        super().__init__()
        self.cfg=dict(width=width,rounds=rounds,view=view)
        self.view=view
        self.rounds=rounds
        m=19+len(technology()[-1])
        self.driver=nn.Sequential(nn.Linear(m,width),nn.SiLU(),nn.Linear(width,width))
        self.response=nn.Sequential(nn.Linear(width+4,width),nn.SiLU(),
                                    nn.Linear(width,width),nn.SiLU())
        self.size=nn.Linear(width,len(STRENGTHS))
        self.extra=nn.Linear(width,1)
        self.margin=nn.Linear(width,1)
        with torch.no_grad():
            self.size.bias.zero_()
            self.size.bias[0]=2.
            self.extra.bias.fill_(-4.)
            self.margin.bias.fill_(-6.)

    def forward(self,g,ids):
        n=len(g.answer)
        y=g.base
        if self.view=='type':
            y=torch.cat([y[:,:4],torch.zeros_like(y[:,4:12]),y[:,12:]],1)
        if self.view=='local':
            y=torch.cat([y[:,:8],torch.zeros_like(y[:,8:12]),y[:,12:13],
                         torch.zeros_like(y[:,13:19]),y[:,19:]],1)
        hidden=self.driver(y)
        init=F.one_hot(g.initial,len(STRENGTHS)).float()
        prior=estimate(g,init)
        cap=prior
        history=[]
        for j in range(self.rounds):
            signals=torch.stack([torch.log1p(cap),torch.log1p(10*cap/g.driver),
                             (cap-prior)/(1.+prior),torch.log1p(cap/8.)],-1)
            if self.view=='type':signals=torch.zeros_like(signals)
            layer=self.response(torch.cat([hidden,signals],1))
            logits=self.size(layer).masked_fill(~g.legal,-10000.)
            prob=logits.softmax(-1)
            next_cap=estimate(g,prob)
            if self.view in ('dynamic','local'):cap=next_cap
            history.append(logits)
        amount=(prob*g.area).sum(-1)
        extra=F.softplus(self.extra(layer)).flatten()
        more=F.softplus(self.margin(layer)).flatten()
        priced=total(amount,ids,n)
        added=total(extra,ids,n)
        endpoint=priced+added
        final=endpoint+total(more,ids,n)
        return final,endpoint,added,history


def load_samples(book,source,start,end,complete=True):
    b=parents(book)
    d=db_open(source)
    header=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(header['engine']==observations() and header['book']==sha(raw(b)),'data lineage')
    pairs=[]
    manifest=[]
    stats=Counter()
    for j in range(start,end):
        r=b['parts']['train'][j]
        hit=fetch(d,(r['digest'],'train',j))
        if not complete and not hit:continue
        require(hit and hit['source']==r['digest'],'missing parent '+str(j))
        values(r)
        require(set(hit['observations'])=={v['graph'] for v in hit['meta']['actions'].values()},'candidate set')
        group=[]
        for key,q in sorted(hit['observations'].items()):
            if not q.get('local'):
                stats['failed']+=1
                continue
            z=inputs(q)
            group.append((key,z))
            stats.update(examples=1,cells=len(z.base),edges=len(z.loads),missing=int((z.labels<0).sum()))
        manifest.append([r['digest'],sha(raw([[k,x.get('local'),x.get('error')]
                                  for k,x in sorted(hit['observations'].items())]))])
        if group:pairs.append((j,r['digest'],group))
    return pairs,dict(stats),sha(raw([header,manifest]))


def sanity(a):
    torch.set_num_threads(1)
    torch.manual_seed(859)
    t=cpu()
    rows,stats,key=load_samples(a.parents,a.source,a.start,a.end,False)
    print(key,len(rows),stats,flush=True)
    qs=[g for _,_,gs in rows[:12] for k,g in gs]
    require(qs,'no placements')
    for view in ('type','static','local','dynamic'):
        net=Resizer(view=view)
        g,idx,n=pack(qs)
        y,e,x,seq=net(g,idx)
        loss=F.cross_entropy(seq[-1],g.labels,ignore_index=-1)+(y-g.answer[:,1]).abs().mean()
        loss.backward()
        for layer in net.parameters():
            require(layer.grad is not None and torch.isfinite(layer.grad).all(),'differentiation')
        print(view,round(loss.item(),4),round(cpu()-t,4),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','source'):p.add_argument(k,type=Path)
    for k,v in dict(start=1024,end=1408).items():p.add_argument('--'+k,type=int,default=v)
    sanity(p.parse_args())
