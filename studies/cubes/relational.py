"""Build verified combinational logic with sets of representations.

An intermediate state code is a collection of partial Boolean predicates
(zero_mask,one_mask). An unassigned state in either mask permits *both*
values, independently of every other bit. Distinct state cubes must be
disjoint. A transition circuit must map every valuation of each cube
into the designated next cube. Visible outputs are always specified.
"""
from pathlib import Path
import sys,time,math
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'transducer'))
from coordinates import (C,np,Graph,coding,bits,ints,sha,raw,require,Stage,Chain,extract,
             possibilities,Counter,itertools,lru_cache,Universe,random,digest,canonical,
             code as predecessor)
from oracle import pairs,separates


def code():return sha(Path(__file__).read_bytes()+(HERE/'expand.cpp').read_bytes()+predecessor().encode())


def norm(z,o):
    require(z>0 and o>0 and not z&o,'invalid predicate')
    return (z,o) if z<o else (o,z)


def total(m,mask):
    return norm(((1<<m)-1)^mask,mask)


def full(m,mode='binary'):
    return tuple(sorted(total(m,w) for w in coding(m,mode)))


@lru_cache(65536)
def separates_pairs(m,bit):
    z,o=bit
    return sum(1<<k for k,(i,j) in enumerate(pairs(m))
                if ((z>>i)&(o>>j) | (z>>j)&(o>>i))&1)


def remaining(m,block):
    todo=(1<<len(pairs(m)))-1
    for bit in block:todo&=~separates_pairs(m,bit)
    return todo


def legal(m,block):
    return (1<=m<=12 and len(block)<=28 and len(set(block))==len(block)
            and all(0<z<o<(1<<m) and not z&o for z,o in block)
            and not remaining(m,block))


@lru_cache(1)
def wrapper():
    nd=np.ctypeslib.ndpointer
    i=nd(dtype=np.int32,flags='C_CONTIGUOUS')
    u=nd(dtype=np.uint64,flags='C_CONTIGUOUS')
    t=C.c_int
    expand=C.CDLL(str(HERE/'_expand.so')).expand
    expand.argtypes=[t,t,u,t,u,t,t,i,i,i,i,t,t,i,i]
    expand.restype=t
    return expand


@lru_cache(512)
def expand_rows(m,n,bit):
    rep=(1<<(1<<n))-1
    return tuple(sum(rep<<(j<<n) for j in range(m) if x>>j&1) for x in bit)


@lru_cache(128)
def pins(m,n):
    fullmask=(1<<(m<<n))-1
    result=[]
    for j in range(n):
        x=sum(((q>>j)&1)<<q for q in range(m<<n))
        result.append((fullmask^x,x))
    return tuple(result)


@lru_cache(8192)
def column(dests,bit):
    return tuple(sum(((mask>>d)&1)<<i for i,d in enumerate(dests)) for mask in bit)


def specification(t,options,audit=True):
    require(1<=t.rows<=64 and len(options)>0,'relation budget')
    allrows=(1<<t.rows)-1
    order=dict.fromkeys(bit for v in options for bit in v)
    indices={x:len(t.values)+j for j,x in enumerate(order)}
    ys=[(allrows^value,value) for value in t.values]
    ys.extend(column(t.destinations,v) for v in order)
    take=[]
    seq=[0]
    for option in options:
        if audit:require(legal(t.following,option),'illegal output code')
        take.extend(range(len(t.values)))
        take.extend(indices[v] for v in option)
        seq.append(len(take))
    require(len(ys)<=8192,'target limit')
    return bits(ys or [(allrows,0)]),ints(seq),ints(take)


def solve(t,block,spec,effort=1,material=False):
    require(legal(t.count,block) and 0<=effort<=8 and 1<=t.n<=4,'input encoding')
    ys,seq,idx=spec
    require(ys.ndim==2 and ys.shape[1]==2 and idx.ndim==seq.ndim==1 and t.rows<=64,'shape')
    xs=bits([expand_rows(t.count,t.n,bit) for bit in block]+list(pins(t.count,t.n)))
    count=len(seq)-1
    area=np.empty(count,np.int32)
    late=np.empty(count,np.int32)
    cap=0 if not material else min(131072,max(2048,len(ys)*256))
    while True:
        dag=np.empty((cap,4),np.int32)
        roots=np.empty(len(ys),np.int32)
        n=wrapper()(len(xs),t.rows,xs,len(ys),ys,count,len(idx),seq,idx,area,late,
                    effort,cap,dag,roots)
        if n==-5 and 0<cap<131072:cap=min(131072,cap*4)
        else:break
    require(n>0 and (not material or n<=cap),'cube synthesis '+str(n))
    return area,late,dag[:n],roots


def matrix(t,left,right,effort):
    spec=specification(t,right)
    rows=[solve(t,v,spec,effort)[:2] for v in left]
    return tuple(np.stack(x) for x in zip(*rows))


def local(t,left,right,wires,g,effort):
    spec=specification(t,(right,))
    areas,depth,inst,roots=solve(t,left,spec,effort,True)
    needed=roots[spec[2]]
    values=[0]+list(wires)+[2*i for i in t.inputs]
    base=len(values)
    want=set(x//2 for x in needed.tolist())
    steps=inst[base:].tolist()
    for j in range(len(inst)-1,base-1,-1):
        if j not in want:continue
        op,a,b,c=steps[j-base]
        require(1<=op<=3 and 0<=min(a,b,c)<=max(a,b,c)<2*j,'invalid instruction')
        want.update((a//2,b//2,c//2))
    def lit(x):return values[x//2]^(x&1)
    bill=0
    for j,(op,x,y,z) in enumerate(steps,base):
        if j not in want:values.append(None);continue
        a,b=lit(x),lit(y)
        v=g.MUX(a,b,lit(z)) if op==3 else (g.XOR(a,b) if op==2 else g.AND(a,b))
        values.append(v)
        bill+=(0,3,6,7)[op]
    require(bill==int(areas[0]),'accounting')
    return [lit(x) for x in needed.tolist()],bill,int(depth[0])


def construct(chain,plan,effort=1):
    chain.validate()
    require(len(plan)==len(chain.sizes) and plan[0]==plan[-1]==(),'interface')
    g=Graph(chain.pins)
    g.out=[None]*chain.outputs
    active=[]
    cost=delay=0
    trace=[]
    free=0
    for t,u,v in zip(chain.stages,plan[:-1],plan[1:],strict=True):
        values,bill,depth=local(t,u,v,active,g,effort)
        for i,z in zip(t.ports,values[:len(t.ports)],strict=True):g.out[i]=z
        active=values[len(t.ports):]
        trace.append(bill)
        cost+=bill
        delay+=depth
        free+=sum(t.following-(z|o).bit_count() for z,o in v)
    require(all(x is not None for x in g.out) and not active,'visible outputs')
    g=g.prune()
    n,d=g.score()
    return g,dict(units=cost,work=trace,bound=delay,free=free,signals=sum(map(len,plan)),
                  aig=n,depth=d,hash=sha(g.binary()))


def tuples(plan):return tuple(tuple(tuple(b) for b in block) for block in plan)

