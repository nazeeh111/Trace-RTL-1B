"""Learnable local circuit construction with a proof of backwards compatibility.

A site is either one fan-in, an output, or all uses of a computed wire.
Insert a new programming input and let it switch that signal between the
old source and a new expression. The disabled state preserves every old
instruction. The enabled state need only realize the new instruction.

The Boolean difference of BOTH observables at a site is computed by a
single counterfactual rollout. It is then possible to solve for the truth
table required of the new expression before proposing its implementation.
"""
from open_search import (sha,raw,Path,torch,cpu,boot,resource,json,np,Counter,defaultdict,
      digest,require,domains,master,Program,unpack,pack,truth,challenge,Rule,read,restore,
      argparse,represent,reverse_state,orient,gen)
from functools import lru_cache
from dataclasses import dataclass
import time

VERSION=1
ALL=3
UINT=np.uint8
FIXED=4


def code():
    import open_search
    return sha(Path(__file__).read_bytes()+open_search.code().encode())


def gate(op,a,b,c):
    if op==0:return a&b
    if op==1:return a^b
    require(op==2,'operator')
    return np.where(a==255,c,(~a&b)|(a&c))


def arity(op):return 3 if op==2 else 2


def evaluate(r,site=None):
    """All pin assignments as columns and all eight A,B,S rows as bits."""
    head=FIXED+r.pins
    seq=np.arange(1<<r.pins,dtype=np.uint16)
    vals=np.empty((head+len(r.gates),len(seq)),UINT)
    vals[:4]=np.array((0,170,204,240),UINT)[:,None]
    for j in range(r.pins):vals[j+4]=((seq>>j)&1)*255
    def take(idx,p,x):return vals[x//2]^(255*((x&1)^int(site==(idx,p))))
    for j,(op,a,b,c) in enumerate(r.gates,head):
        vals[j]=gate(op,take(j,0,a),take(j,1,b),take(j,2,c))
        if site==(j,ALL):vals[j]^=255
    y=take(len(vals),0,r.roots[0])
    z=take(len(vals),1,r.roots[1])
    return vals,y.astype(np.uint16)|(z.astype(np.uint16)<<8)


@dataclass(frozen=True,order=True)
class Hole:
    node:int
    port:int
    wire:int
    limit:int


def holes(r):
    # A controlled pin can already realize either constant. A single
    # occurrence of it may still need to receive a data-driven variable.
    head=FIXED+r.pins
    n=head+len(r.gates)
    fanout=Counter(x//2 for op,*pins in r.gates for x in pins[:arity(op)])
    fanout.update(x//2 for x in r.roots)
    for j,(op,*pins) in enumerate(r.gates,head):
        for port,v in enumerate(pins[:arity(op)]):
            yield Hole(j,port,v//2,j)
        if fanout[j]>1:yield Hole(j,ALL,j,j)
    for port,v in enumerate(r.roots):yield Hole(n,port,v//2,n)


def taps(r,s,constants=False):
    for v in range(s.limit):
        if FIXED<=v<FIXED+r.pins or (not constants and not v) or v==s.wire:continue
        for phase in (0,1):yield 2*v+phase
    yield 2*s.wire+1


def switch(r,s,lit,logic=()):
    """Emit a new gate, plus any expression that feeds its alternate arm.

    Expression literals refer to original nodes or to temporaries numbered
    starting at the original graph size. Keep all original signed uses.
    """
    require(s in holes(r),'unknown hole')
    base=FIXED+r.pins
    n=base+len(r.gates)
    table={i:2*i for i in range(base)}
    edges=[]
    new_pin=2*base
    def add(op,a,b,c=0):
        edges.append((int(op),a,b,c))
        return 2*(base+len(edges))
    def get(x):return table[x//2]^(x&1)
    def splice():
        for i,(op,x,y,z) in enumerate(logic):
            table[n+i]=add(op,get(x),get(y),get(z) if op==2 else 0)
        return add(2,new_pin,table[s.wire],get(lit))
    for j,(op,x,y,z) in enumerate(r.gates,base):
        pins=[get(x),get(y),get(z)]
        if s.node==j and s.port!=ALL:
            require(pins[s.port]//2==table[s.wire]//2,'unrelated edge')
            pins[s.port]=splice()^(pins[s.port]&1)
        table[j]=add(op,*pins)
        if s.node==j and s.port==ALL:table[j]=splice()
    roots=list(map(get,r.roots))
    if s.node==n:roots[s.port]=splice()^(roots[s.port]&1)
    return Program(r.pins+1,tuple(edges),tuple(roots))


class Effects:
    def __init__(self,key):
        r=self.program=unpack(key)
        self.wires,self.before=evaluate(r)
        require(np.array_equal(self.before,truth(key)),'semantics mismatch')
        self.sites=list(holes(r))
        self.diff=np.stack([evaluate(r,(s.node,s.port))[1]^self.before for s in self.sites])
        self.source=np.stack([self.wires[s.wire] for s in self.sites])
        self.enabled=self.before[None,:]
        self.n=len(self.wires)

    def changed(self,j,taps):
        wires=self.wires
        tap=np.asarray(taps,np.int32)[:,None]
        values=wires[tap[:,0]//2]^((tap&1)*255).astype(UINT)
        delta=(self.source[j]^values).astype(np.uint16)*257
        return self.enabled^(delta&self.diff[j])

    def obligations(self,pair):
        """Recover the partial function of the missing edge on each state.

        A bit demanding a change on an insensitive output proves that
        this intervention cannot work. If both outputs depend on the same
        edge on that input they must ask for the *same* change.
        """
        d=self.diff
        left=(d&255).astype(UINT)
        right=(d>>8).astype(UINT)
        for phase,(y,n) in enumerate((pair,reverse_state(pair))):
            err=self.enabled^(y+256*n)
            bad=(err&~d)!=0
            a=(err&255).astype(UINT)
            b=(err>>8).astype(UINT)
            bad|=((a^b)&left&right)!=0
            rows,words=np.nonzero(~bad)
            care=left[rows,words]|right[rows,words]
            required=(self.source[rows,words]^a[0,words]^
                      (b[0,words]&~left[rows,words]))&care
            yield phase,rows,words,required,care


def enabled_pairs(items):
    result={}
    u,ix=np.unique(items,return_inverse=True)
    labels=[]
    for x in u.tolist():
        y,n=x&255,x>>8
        t=represent(y,n)
        labels.append(-1 if t is None else t[0]+256*t[1])
    return np.asarray(labels,np.int32)[ix.reshape(items.shape)]


def pair(x):return (int(x)&255,int(x)>>8)


def solutions(e,op):
    """Deterministic recovery using only the residual obligations."""
    result=set()
    for phase,indices,words,desired,care in e.obligations(op):
        for row in np.unique(indices):
            select=indices==row
            keys=list(taps(e.program,e.sites[row]))
            labels=np.asarray(keys,np.int32)
            want=desired[select]
            bits=care[select]
            signals=e.wires[labels//2][:,words[select]]^((labels%2)[:,None]*255).astype(UINT)
            match=np.any(((signals^want)&bits)==0,axis=1)
            result.update((int(row),key) for key,ok in zip(keys,match) if ok)
    return result


def tests(a):
    boot()
    t=cpu()
    data,metadata=domains.load(a.archive)
    keys=master(data)
    count=Counter()
    rng=np.random.default_rng(12091)
    for idx in rng.choice(len(keys),a.n,replace=False):
        e=Effects(keys[idx])
        winners=defaultdict(set)
        for i,site in enumerate(e.sites):
            terms=list(taps(e.program,site))
            y=e.changed(i,terms)
            h=enabled_pairs(y)
            for j,lit in enumerate(terms):
                item=pack(switch(e.program,site,lit))
                observations=truth(item)
                n=len(e.before)
                require(np.array_equal(observations[:n],e.before),'changed earlier instructions')
                require(np.array_equal(observations[n:],y[j]),'wrong counterfactual')
                for goal in set(h[j].tolist())-{-1}:winners[pair(goal)].add((i,lit))
                count.update(sites_checked=1,words=n)
        for k in rng.choice(len(winners),min(48,len(winners)),replace=False):
            op=sorted(winners)[k]
            require(solutions(e,op)==winners[op],'partial assignment')
            count.update(goals=1)
        for k in range(15):
            op=represent(*rng.integers(0,256,2).tolist())
            if op is None:continue
            require(solutions(e,op)==winners.get(op,set()),'unsatisfied obligation')
            count.update(queries=1)
        count.update(programs=1)
        if not count['programs']%8:print('progress',dict(count),cpu()-t,flush=True)
    print('checked',dict(count),cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--n',type=int,default=24)
    tests(p.parse_args())

