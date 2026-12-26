"""Eliminate arbitrary bundles of steering bits across a whole vector.

A binary step may pair configurations differing in multiple bits. The
remaining selector signals are updated so the pairing is reversible.
The logic realizing these new predicates is charged like any other gate.
No source names or functional opcodes are consumed.
"""
from tablegen import Path,np,check,lru_cache,Table,sha,raw
from itertools import combinations
import sys
import ctypes as C

HERE=Path(__file__).resolve().parent
FORGE=HERE.parents[1]/'forge'
sys.path.append(str(FORGE/'agent'))
from graph import Graph


def version():
    return sha(b''.join((HERE/k).read_bytes() for k in ('tablegen.py','routing.py','steer.cpp'))+
               (FORGE/'agent/graph.py').read_bytes())


def bitlist(bits,n):
    return tuple(i for i in range(n) if bits>>i&1)


@lru_cache(None)
def actions(n):
    check(1<=n<=9,'selector width')
    out=[]
    for size in range(1,min(3,n)+1):
        for ids in combinations(range(n),size):
            cut=sum(1<<i for i in ids)
            out.append((cut,0))
            if size!=1:continue
            for j in range(n):
                if not cut>>j&1:out.append((cut,1<<j))
            if n>=3:out.append((cut,((1<<n)-1)^cut))
    return tuple(out)


@lru_cache(None)
def layout(n,cut,change):
    check((cut,change) in actions(n),'operation')
    left=bitlist(cut,n)
    rest=bitlist(~cut,n)
    def spread(t,cols):return sum(((t>>j)&1)<<i for j,i in enumerate(cols))
    index=[[spread(i,rest)^spread(j,left)^(change if j else 0)
            for j in range(1<<len(left))] for i in range(1<<len(rest))]
    assert sorted(k for row in index for k in row)==list(range(1<<n))
    return left,rest,np.asarray(index,np.int32)


def selector(g,cols,pattern,cache):
    """Small exact predicates shared by all outputs of the layer."""
    mask=(1<<(1<<len(cols)))-1
    if pattern&1:return selector(g,cols,mask^pattern,cache)^1
    if pattern==0:return 0
    key=cols,pattern
    if key in cache:return cache[key]
    check(len(cols)>0 and pattern<=mask,'selector')
    half=1<<(len(cols)-1)
    a=selector(g,cols[:-1],pattern&((1<<half)-1),cache)
    b=selector(g,cols[:-1],pattern>>half,cache)
    cache[key]=g.MUX(cols[-1],a,b)
    return cache[key]


def join(g,select,arms,memo,terms):
    if len(set(arms))==1:return arms[0]
    # Share complements. Prefer the phase with more zero arms.
    flip=arms.count(1)>arms.count(0) or (arms.count(1)==arms.count(0) and arms[0]&1)
    key=tuple(v^1 for v in arms) if flip else arms
    if key not in memo:
        groups={}
        for i,v in enumerate(key):groups[v]=groups.get(v,0)|(1<<i)
        if len(groups)==2:
            a,b=groups
            cond=selector(g,select,groups[b],terms)
            y=g.MUX(cond,a,b)
        else:
            y=g.ANY(g.AND(v,selector(g,select,word,terms)) for v,word in groups.items() if v)
        memo[key]=y
    return memo[key]^int(flip)


def layer(g,signals,rows,action):
    n=len(signals)
    cut,change=action
    left,rest,index=layout(n,cut,change)
    select=tuple(signals[i] for i in left)
    live=tuple(g.XOR(signals[j],select[0]) if change>>j&1 else signals[j] for j in rest)
    view=rows[index].transpose(0,2,1)
    memo={}
    terms={}
    out=np.array([[join(g,select,tuple(v),memo,terms) for v in row] for row in view.tolist()],np.int32)
    return live,out


def render(g,selectors,rows,plan):
    """The variable index in each action addresses the remaining selectors."""
    check(1<=len(selectors)<=9 and len(rows)==1<<len(selectors) and len(rows[0])>=1,'shape')
    for move in plan:selectors,rows=layer(g,selectors,rows,tuple(move))
    check(not selectors and len(rows)==1,'unfinished program')
    return rows[0].tolist()


def emit(t,plan):
    g=Graph(t.inputs+t.selectors)
    g.out=render(g,tuple(2*(i+t.inputs+1) for i in range(t.selectors)),t.data,plan)
    return g.prune()


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_steer.so'))
    array=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.replay_bus.argtypes=[C.c_int]*4+[array]*3
    lib.replay_bus.restype=C.c_int
    return lib


def verify(t,g):
    check(g.n==t.inputs+t.selectors and len(g.out)==t.width,'interface')
    edges=np.ascontiguousarray(g.gates[g.n+1:],np.int32).reshape(-1,2)
    ok=native().replay_bus(t.inputs,t.selectors,t.width,len(edges),edges,np.asarray(g.out,np.int32),
                           np.ascontiguousarray(t.data,np.int32))
    check(ok==1,'symbolic replay failed')
    return g


def uniform(n,width=1,reverse=False):
    result=[]
    while n:
        take=min(n,width)
        bits=(1<<take)-1
        result.append((bits<<(n-take) if reverse else bits,0))
        n-=take
    return tuple(result)


def mutate(n,rng):
    result=[]
    while n:
        step=rng.choice(actions(n))
        n-=step[0].bit_count()
        result.append(step)
    return tuple(result)


def test():
    import time,random,json
    from tablegen import create,FAMILIES
    rng=random.Random(591)
    counts=0
    assignments=0
    t0=time.process_time()
    for family in FAMILIES['train']:
        for number in range(8):
            t=create(family,number)
            if not t:continue
            for plan in [*(uniform(t.selectors,w,s) for w in (1,2,3) for s in (True,False)),
                         *(mutate(t.selectors,rng) for _ in range(6))]:
                g=verify(t,emit(t,plan))
                counts+=1
                assignments+=t.width*(1<<t.selectors)
                g.out[rng.randrange(t.width)]^=1
                try:verify(t,g)
                except ValueError as e:check(str(e)=='symbolic replay failed','wrong error')
                else:raise AssertionError('accepted bad output')
    print(json.dumps(dict(programs=counts,word_bits=assignments,corrupt=counts,cpu=time.process_time()-t0)))


if __name__=='__main__':test()
