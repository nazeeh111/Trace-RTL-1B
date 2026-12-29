"""Defer one signal until the model has finished inventing the other two.

Each opcode has four data assignments and one shared scalar value per
fresh control. Rows are packed consecutively so shifts align at bit 4j.
Satisfiability is exact. The implementation price is a search heuristic.
No values of the deferred wire are inputs to the neural program.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'readout'))
from missing import (sha,raw,require,cpu,Path,Counter,read,restore,library,semantic,variable,scalar,
                     basis,op,dataclass,composition,Program,space,inspect,pack,reduce_problem,
                     code as holes)
from symbols import flip,parts
from itertools import combinations,permutations,product
from functools import lru_cache
from reverse import argparse,random,time,json,reference,resource


def code():return sha(Path(__file__).read_bytes()+holes().encode())


def table(expr,m):return sum(int(t)<<(4*i) for i,t in enumerate(semantic(expr,2,m)))


def price(nodes):
    return sum(dict(and_=3,or_=3,xor_=6,mux_=7).get(q[0]+'_',0) for q in nodes)


def bit_rows(v):return pack(int(t) for t in v)


@lru_cache(None)
def nibble(m):
    n=1<<m
    require(1<=n<=512,'opcode count')
    full=(1<<(4*n))-1
    return full,full//15


def reduce4(x,m):
    _,pattern=nibble(m)
    v=x|(x>>2)
    return (v|(v>>1))&pattern


def compact(x,m):
    """Extract the low bit of each four-bit group in logarithmic time."""
    v=x&nibble(m)[1]
    for k in range(m):
        width=1<<k
        stride=8*width
        mask=((1<<(4<<m))-1)//((1<<stride)-1)*((1<<(2*width))-1)
        v=(v|(v>>(3*width)))&mask
    return v


def material(signals,z,m):
    """Interpret the signed-literal instructions without importing a policy."""
    high=basis(m)[0]
    atoms=list(signals)
    def use(v):
        require(type(v) is int and -2<=v<2*len(atoms),'invalid address')
        a=atoms[v//2] if v>=0 else scalar(0)
        return flip(a,high) if v&1 else a
    for i,j,k in z['gates']:
        require(0<=i<j<len(atoms) and 0<=k<=4,'bad instruction')
        atoms.append(op('xor' if k==4 else 'and',high,use(2*i+(k&1)),use(2*j+(k>>1&1))))
    x,y=map(use,z['roots'])
    return x,y


def fill(m,known,on,off,reuse=True):
    """Interpolate the missing truth rows using existing nodes or new logic.

    A zero-gate test tries existing literals and one arbitrary opcode bit.
    A one-gate test allows literal pairs, a fresh scalar and multiplexing.
    A total Shannon expansion in A and B guarantees a feasible completion
    for every joint model solution. Count the extra logic after sharing.
    """
    full,pattern=nibble(m)
    ctl=basis(m)[0]
    require(not (on&off) and 0<=on<=full and 0<=off<=full,'contradictory demands')
    pool=set().union(*(parts(t) for t in known)) if reuse else set()
    inputs=(variable(0),variable(1))
    seen={0,full}
    wires=[]
    signed=[]
    for h in (*inputs,*sorted(pool,key=lambda k:(len(parts(k)),k))):
        if h[0] in ('s','n'):continue
        v=table(h,m)
        if v in seen:continue
        wires.append((v,h))
        signed.extend([(v,h),(v^full,flip(h,ctl))])
        seen.update((v,v^full))

    def cost(t):
        new=parts(t)-pool
        # Shared control signals are cheaper than a gate in every lane.
        return (price(new),len([x for x in new if x[0]=='s' and x[1] not in (0,ctl)]),len(new),t)

    def dynamic(yes,no):
        a,b=reduce4(yes,m),reduce4(no,m)
        if a&b:return None
        if not a:return scalar(0)
        if not b:return scalar(ctl)
        return scalar(compact(a,m))

    def leaf(yes,no):
        for v,t in signed:
            if not (yes&~v or no&v):return t
        return dynamic(yes,no)

    def one(yes,no):
        f=leaf(yes,no)
        if f is not None:return f
        synt=[]
        mask=yes|no
        for (a,x),(b,y) in combinations(signed,2):
            for k,h in (('and',a&b),('or',a|b),('xor',a^b)):
                if not ((h^yes)&mask):synt.append(op(k,ctl,x,y))
        for a,x in signed:
            if not yes&~a:
                c=dynamic(yes,no&a)
                if c is not None:synt.append(op('and',ctl,c,x))
            if not no&a:
                c=dynamic(yes&~a,no)
                if c is not None:synt.append(op('or',ctl,c,x))
            c=dynamic((a^yes)&mask,(a^no)&mask)
            if c is not None:synt.append(op('xor',ctl,c,x))
        if synt and min(map(cost,synt))[0]<=3:return min(synt,key=cost)
        for a,x in wires:
            l=leaf(yes&~a,no&~a)
            if l is None:continue
            r=leaf(yes&a,no&a)
            if r is not None:synt.append(op('mux',ctl,x,l,r))
        # Choose the entire literal separately for each opcode.
        # A scalar mux cannot choose differently across data assignments.
        failed=[(reduce4((v^yes)&mask,m),t) for v,t in signed]
        for (a,x),(b,y) in combinations(failed,2):
            if a&b:continue
            synt.append(op('mux',ctl,scalar(compact(a,m)),x,y))
        return min(synt,key=cost) if synt else None

    answer=one(on,off)
    if answer is None:
        candidates=[]
        for a,x in wires[:2]:
            left=one(on&~a,off&~a)
            right=one(on&a,off&a)
            require(left and right,'incomplete Shannon expansion')
            candidates.append(op('mux',ctl,x,left,right))
        answer=min(candidates,key=cost)
    v=table(answer,m)
    require(not (on&~v or off&v),'wrong completion')
    return answer,cost(answer)[:3]


def test(a):
    t=cpu()
    rng=random.Random(31476)
    z=Counter()
    for m in range(10):
        n=1<<m
        full,pattern=nibble(m)
        for k in range(a.count):
            w=rng.getrandbits(n*4)
            x=compact(reduce4(w,m),m)
            require(x==pack(bool(w>>(4*i)&15) for i in range(n)),'bad packing')
            y=rng.getrandbits(n*4)
            ctl=basis(m)[0]
            u=op('xor',ctl,variable(0),scalar(rng.getrandbits(n)))
            v=op('and',ctl,u,variable(1))
            on,off=w&y,w&~y
            for reuse in (False,True):
                f,c=fill(m,(u,v),on,off,reuse)
                vals=semantic(f,2,m)
                for i,h in enumerate(vals):
                    require((h&(off>>(4*i)&15))==0 and (~h&(on>>(4*i)&15))==0,'mismatch')
                z['trials']+=1
                z['rows']+=n*4
            f,c=fill(m,(v,),table(u,m),full^table(u,m))
            require(c[0]==0,'failed to reuse hidden gate')
        print(m,dict(z),round(cpu()-t,3),flush=True)
    try:fill(0,(),1,1)
    except ValueError:print('contradiction rejected',flush=True)
    else:raise AssertionError('contradiction accepted')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=32)
    test(p.parse_args())

