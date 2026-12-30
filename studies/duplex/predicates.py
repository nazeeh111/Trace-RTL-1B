"""Generate shared decoder predicates from correlated sets of witnesses.

A state is a set of still-legal physical programs *per opcode*. Any
single truth column respecting its forced zeros and ones admits at least
one continuation. Two such columns chosen independently need not do so.
An action constructs a whole Boolean function and restricts the state.
"""
from mix import (Path,np,read,restore,pack,sha,raw,unpack,Counter,require,assignments,
    Instantiated,bind,branch,challenge,code as prior,training,time,cpu,json,db_open,fetch,
    zlib,argparse,dataclass,lru_cache,gzip,torch,validate,resource)
from boundary import Scan,factors,Graph,Control
from symbols import cof,support,basis
from functools import cached_property
import itertools


def code():return sha(Path(__file__).read_bytes()+prior().encode())


def number(v):return sum(int(x)<<j for j,x in enumerate(v))


def packet(t,p,k,size):return p|(branch(t,k)[0]<<size)


@dataclass
class Domain:
    m:int
    key:bytes
    values:tuple
    bits:tuple
    pins:tuple
    records:tuple

    @classmethod
    def make(cls,values,key):
        r=unpack(key)
        words=assignments(r,values)
        n=len(values)
        m=(n-1).bit_length()
        w=r.pins+1
        require(n==1<<m and m<=8,'opcode width')
        groups={t:{packet(t,u,k,r.pins):(u,k) for u,k in v} for t,v in words.items()}
        records=tuple(groups[t] for t in values)
        # Keep a compact bitset per row with position equal to the
        # index in its ordered list, not a value in the full alphabet.
        masks=tuple((1<<len(v))-1 for v in records)
        cols=tuple(tuple(number((p>>j)&1 for p in row) for row in records) for j in range(w))
        return cls(m,key,values,masks,cols,records)

    @property
    def width(self):return len(self.pins)

    @property
    def initial(self):return Frame(self,self.bits,())

    def solve(self,state):
        require(len(state.trace)==self.width and all(t.bit_count()==1 for t in state.bits),'unfinished')
        assignment=tuple(list(d.values())[v.bit_length()-1] for v,d in zip(state.bits,self.records,strict=True))
        return Instantiated.checked(self.values,unpack(self.key),assignment),assignment


def compatible(on,off,x):return not ((~x&on)|(x&off))


@lru_cache(200000)
def cheapest(m,on,off):
    # Shannon decision-tree cost is only a bound on this construction,
    # before extraction of common subexpressions by the graph builder.
    full,pins=basis(m)
    if not on:return 0,0
    if not off:return 0,full
    options=[]
    for j,x in enumerate(pins):
        al,ah=cof(m,on,j)
        bl,bh=cof(m,off,j)
        if al==ah and bl==bh:continue
        if not (al&bh or ah&bl):
            options.append(cheapest(m,al|ah,bl|bh))
            continue
        l,a=cheapest(m,al,bl)
        r,b=cheapest(m,ah,bh)
        v=(a&~x)|(b&x)
        if a==b:penalty=0
        elif a in (0,full) or b in (0,full):penalty=1
        else:penalty=3
        if a^b==full:
            if a in (0,full):penalty=0
            r=0
        options.append((l+r+penalty,v))
    return min(options)


@lru_cache(200000)
def complete(m,on,off):
    f=basis(m)[0]
    output={on,f^off,cheapest(m,on,off)[1],cheapest(m,off,on)[1]^f}
    for j,x in enumerate(basis(m)[1]):
        lo,hi=cof(m,on,j)
        zl,zh=cof(m,off,j)
        if lo==hi and zl==zh:continue
        if not (lo&zh or hi&zl):output.add(cheapest(m,lo|hi,zl|zh)[1])
        else:
            a=cheapest(m,lo,zl)[1]
            b=cheapest(m,hi,zh)[1]
            output.add((a&~x)|(b&x))
    require(all(compatible(on,off,x) for x in output),'infeasible completion')
    return tuple(sorted(output))


@dataclass
class Frame:
    task:Domain
    bits:tuple
    trace:tuple

    @cached_property
    def forced(self):
        assigned={k for k,x in self.trace}
        return {j:(number(not(v&~p) for v,p in zip(self.bits,col,strict=True)),
                   number(not(v&p) for v,p in zip(self.bits,col,strict=True)))
                for j,col in enumerate(self.task.pins) if j not in assigned}

    @cached_property
    def literals(self):
        f,pins=basis(self.task.m)
        known={0,*pins,*(x for j,x in self.trace)}
        return known|{x^f for x in known}

    def next(self,j,x):
        on,off=self.forced[j]
        require(compatible(on,off,x),'incompatible row')
        take=tuple(v&(p if x>>i&1 else ~p) for i,(v,p) in
                   enumerate(zip(self.bits,self.task.pins[j],strict=True)))
        require(all(take),'eliminated every program')
        return Frame(self.task,take,self.trace+((j,x),))

    def options(self):
        for j,(on,off) in self.forced.items():
            options=set(complete(self.task.m,on,off))
            options.update(z for z in self.literals if compatible(on,off,z))
            for v in sorted(options):yield j,v

    def price(self):
        g=Graph(self.task.m)
        c=Control(g,[2*j for j in range(1,self.task.m+1)])
        table=dict(self.trace)
        g.out=[c.lower(table[j]) for j in sorted(table)]
        if not g.out:return 0,0
        g=g.prune()
        return g.score()

    def solved(self):
        # Commit determined controls immediately. This does not remove
        # freedom from any other site.
        done=list(self.trace)
        f=basis(self.task.m)[0]
        for j,(on,off) in self.forced.items():
            if on|off==f:done.append((j,on))
        return Frame(self.task,self.bits,tuple(done)) if len(done)>len(self.trace) else self


def cost(final):
    graph,delay=final.price()
    return 10*graph+delay


def exact(origin,limit):
    cache={}
    expanded=0
    def visit(st):
        nonlocal expanded
        v=st.solved()
        key=tuple(sorted(v.trace))
        if key in cache:return cache[key]
        if not v.forced:
            rec=cost(v),v.trace
            cache[key]=rec
            return rec
        if expanded>=limit:return None
        expanded+=1
        results=[p for j,x in v.options() if (p:=visit(v.next(j,x))) is not None]
        if not results:return
        result=min(results)
        cache[key]=result
        return result
    result=visit(origin)
    return result,expanded,len(cache)


def survey(a):
    data=training(a.src,a.book,a.n)
    h=cpu()
    d=Counter()
    med=Counter()
    rng=np.random.default_rng(a.seed)
    for j,(row,v,p) in enumerate(data):
        for key in p[:a.cap]:
            dom=Domain.make(v,key)
            root=dom.initial.solved()
            baseline=bind(unpack(key),v,'local',rng)
            q=Instantiated.checked(v,unpack(key),baseline)
            entries=q.settings+(number(q.initial),)
            local=Frame(dom,(),tuple(enumerate(entries)))
            path=[]
            s=root
            while s.forced:
                options=list(s.options())
                path.append(len(options))
                i,x=options[0]
                s=s.next(i,x).solved()
            candidate,answer=dom.solve(s)
            if a.prove:
                g=candidate.graph(row['width'],'linear')
                validate(v,row['width'],{sha(g.binary()):g})
            d.update(jobs=1,queries=sum(path),decisions=len(path),local=cost(local),
                    simple=cost(s),active=int(bool(path)))
            med[len(path)]+=1
            if a.limit:
                (value,plan),expanded,n=exact(root,a.limit)
                d.update(best=value,expanded=expanded,unique=n,full=int(expanded<a.limit),
                         improved=int(value<cost(local)))
        if j<2 or j%8==7:print(j,dict(d),round(cpu()-h,3),flush=True)
    print('depth',sorted(med.items()))
    print('finished',dict(d),round(cpu()-h,3),resource.getrusage(0).ru_maxrss)


def options():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src'):p.add_argument(k,type=Path)
    for k,v in dict(seed=39199,n=32,cap=1,limit=32).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--prove',action='store_true')
    return p


if __name__=='__main__':survey(options().parse_args())

