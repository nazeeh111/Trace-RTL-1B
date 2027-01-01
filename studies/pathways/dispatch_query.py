"""Search over command representations and retargetable joint circuits.

Group operations only on identical four-row obligations. For a fixed
choice of state orientation, use exact intersections to test a code.
A control column is a Boolean function of the command. After decoding,
a second, exhaustive pass is free to choose any compatible control word.
"""
from dispatch_cell import (Law,Cell,domain,options,answers,assign,catalog,axes,mask,bit,
       product,combinations,dataclass,pack,Problem,Solution,lru_cache,Counter,json,raw,
       cpu,require,resource,torch,Path,sys,sha,argparse,asdict)
from collections import defaultdict
from functools import reduce
from operator import and_


@dataclass(frozen=True)
class Ask:
    law:Law
    relation:Problem
    flips:tuple
    given:tuple
    words:tuple
    category:str

    @property
    def signature(self):
        p=self.relation
        return p.inputs,p.allowed,p.mask

    def instantiate(self,values,sol):
        sol.verify(self.relation)
        n=len(self.words)
        keys=tuple((r.origin,r.transition,r.emit,int(r.flag),r.end) for r in values)
        valid=answers(self.law,sol,n,domain(values),self.flips)
        missing=tuple(s for s,h in valid.items() if not h)
        require(not set(self.given).intersection(missing),'seed instructions not covered')
        if missing:return None,missing
        codes=assign(keys,valid,n)
        return Cell(self.law,n,sol,codes,values).check(),()


def truth(w):
    return sum((h&1)<<t for t,h in enumerate(w)),sum((h>>1)<<t for t,h in enumerate(w))


@lru_cache(8192)
def labels(law,key,phases):
    # A code need not be unique. Generate each admissible transfer
    # implementation before forming the command-bit columns.
    selected={}
    for entries,cert in options(law,key):
        for z in phases:
            masks=tuple(entries[i^z] for i in range(4))
            rows=[tuple(k for k in range(4) if bit(v,k)) for v in masks]
            for pair in product(*rows):
                a,b=truth(pair)
                cost=(z!=0,sum(cert),z,cert)
                if (a,b) not in selected or cost<selected[a,b][0]:
                    selected[a,b]=cost,masks
    return tuple(sorted((a,b,x,y) for (a,b),(x,y) in selected.items()))


# A different spelling of essentially the same column (a constant, an
# existing bit, or a complement) never consumes a new programming pin.
def columns(rows):
    n=len(rows)
    full=(1<<n)-1
    ans=[]
    for i in range(2):
        for j in range(4):
            x=mask(bit(r[i],j) for r in rows)
            x=min(x,full^x)
            if x and x not in ans:ans.append(x)
    return tuple(ans)


SIMPLE=(0,15,10,12,5,3,6,9,8,1,14,7,2,4,13,11)


def select(groups,source):
    # Prefer a common x, y, generate, or low-entropy truth vector in
    # one of the two coordinates. A later writer chooses the actual DAG.
    pref,axis=source
    def score(x):
        p,q,aux,rel=x
        a,b=(q,p) if axis else (p,q)
        return (a!=pref,4*SIMPLE.index(a)+SIMPLE.index(b),aux,a,b)
    rows=[min(g,key=score) for g in groups]
    if pref==-1:return tuple(rows)
    # Coordinate updates penalize the number of *distinct* responses
    # across the whole instruction family rather than individual rows.
    def cost(i,x):
        rows[i]=x
        cols=columns(rows)
        return (len(cols),sum(s.bit_count() for s in cols),score(x))
    for i,g in enumerate(groups):
        if len(g)>1:rows[i]=min(g,key=lambda x:cost(i,x))
    return tuple(rows)


def obligation(s):
    return tuple(reduce(and_,x) for x in zip(*s,strict=True))


def project(law,keys,rows,controls,phases,category):
    if not 0<len(controls)<=8:return
    op=tuple(sum(bit(s,i)<<t for t,s in enumerate(controls)) for i in range(len(keys)))
    req=defaultdict(list)
    for j,q in enumerate(op):req[q].append(rows[j][3])
    if len(req)>64:return
    masks={word:obligation(xs) for word,xs in req.items()}
    if any(not all(z) for z in masks.values()):return
    values=[(i+4*word,masks[word][i]) for word in sorted(masks) for i in range(4)]
    limit=(1<<len(values))-1
    x=tuple(mask(bit(s,j) for s,_ in values) for j in range(len(controls)+2))
    require(len({min(a,limit^a) for a in x}|{0})==len(x)+1,'aliased pin')
    y=tuple(mask(bit(v,j) for _,v in values) for j in range(4))
    return Ask(law,Problem(x,y,limit),phases,keys,controls,category)


def compact(law,keys,rows,phases,category):
    controls=columns(rows)
    if not 0<len(controls)<=8:return
    q=project(law,keys,rows,controls,phases,category)
    if q is None:return
    yield q
    # Optional command omissions require an exact proof that every
    # group still admits a common pair for all four local operand rows.
    for i in reversed(range(len(controls))):
        small=controls[:i]+controls[i+1:]
        candidate=project(law,keys,rows,small,phases,category+'.reduce')
        if candidate is not None:
            q=candidate
            controls=small
    if controls!=columns(rows):yield q


def variants(keys,category='all'):
    # Keep every represented arithmetic transition, including scalar-only
    # uses of state. Missing instructions are *local logic only*.
    active=tuple(k for k in keys if k[1])
    other=tuple(k for k in keys if not k[1])
    yield keys,'all'
    if category=='all':return
    if len(other)>=3 and active:
        for n,k in enumerate(other):
            yield tuple(s for s in keys if s!=k),'leave-one'
        retain=other[::2]
        yield active+retain,'alternating'


def requests(values,budget=64,category='all'):
    require(category in ('all','open','mix') and budget>0,'request class')
    keys=domain(values)
    laws=list(catalog())
    recipes=[(-1,0),(10,1),(8,1),(12,1),(0,1),(6,0),(15,0),(10,0)]
    tickets=[]
    observed=set()
    schedules=[(0,),(0,2),(0,1),(0,2,1,3)]
    for source in recipes:
        for phases in schedules:
            for law in laws:
                for wanted,kind in variants(keys,category):
                    if category=='open' and kind=='all':continue
                    options_=[labels(law,k,phases) for k in wanted]
                    if not all(options_):continue
                    rows=select(options_,source)
                    for q in compact(law,wanted,rows,phases,kind):
                        if q.signature in observed:continue
                        if not 3<=len(q.relation.inputs)<=10:continue
                        observed.add(q.signature)
                        tickets.append(q)
                        if len(tickets)==budget:return tickets
    return tickets

