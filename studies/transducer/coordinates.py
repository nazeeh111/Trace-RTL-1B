"""Synthesis for arbitrary, possibly redundant, encodings at every boundary.

A coordinate is any nonconstant subset of reachable residual states,
modulo complementation. Different stages may use different encodings
and widths. Only subsets collectively separating all states are legal.
"""
from residual_states import (Path,Graph,Universe,unfold,extract,Stage,Chain,sha,raw,require,Counter,
        dataclass,math,itertools,lru_cache,defaultdict,HERE,code as transitions,digest)
import numpy as np
import ctypes as C
import random


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'decoder.cpp').read_bytes()+transitions().encode())


def ints(x):return np.ascontiguousarray(x,np.int32)
def bits(x):return np.ascontiguousarray(x,np.uint64)


@lru_cache(None)
def native():
    ptr=np.ctypeslib.ndpointer
    i=ptr(dtype=np.int32,flags='C_CONTIGUOUS')
    t=C.c_int
    u=ptr(dtype=np.uint64,flags='C_CONTIGUOUS')
    decode=C.CDLL(str(HERE/'_decoder.so')).decode
    decode.argtypes=[t,t,u,t,u,t,t,i,i,i,i,t,i,i]
    decode.restype=C.c_int
    return decode


@lru_cache(16)
def possibilities(m):
    require(1<=m<=12,'state size')
    return tuple(range(2,1<<m,2))


def canonical(x,m):
    require(0<=x<1<<m,'mask')
    return x^((1<<m)-1) if x&1 else x


def wire(mask,q):return (mask>>q)&1


def belongs(m,coordinates):
    return (len(set(coordinates))==len(coordinates) and all(2<=x<1<<m and x%2==0 for x in coordinates)
       and len({tuple(wire(x,q) for x in coordinates) for q in range(m)})==m)


def label_code(labels):
    m=len(labels)
    require(sorted(labels)==list(range(m)),'labels')
    return tuple(sorted(canonical(sum(((z>>j)&1)<<q for q,z in enumerate(labels)),m)
                       for j in range((m-1).bit_length())))


def coding(m,kind):
    if kind=='binary':return label_code(range(m))
    if kind=='gray':
        labels=[q^(q>>1) for q in range(m)]
        return tuple(sorted(sum(wire(v,j)<<i for i,v in enumerate(labels)) for j in range((m-1).bit_length())))
    if kind=='onehot':return tuple(sorted({canonical(1<<q,m) for q in range(m)}-{0}))
    if kind=='prefix':return tuple(sorted((1<<m)-(1<<q) for q in range(1,m)))
    if kind=='omit':return tuple(1<<q for q in range(1,m))
    raise ValueError('coding')


STANDARD=('binary','gray','omit','onehot','prefix')


@lru_cache(128)
def base(m):
    return tuple(dict.fromkeys(coding(m,k) for k in STANDARD))


@lru_cache(512)
def alphabet(z):
    """All possible bits *of the next state* evaluated on this stage."""
    m,n,children,values=z
    w=1+max(children)
    require(1<=m<=12 and (m<<n)<=64 and len(children)==m<<n,'row budget')
    inputs=tuple(sum(wire(i,j)<<i for i in range(m<<n)) for j in range(n))
    basis=[0]*w
    for i,c in enumerate(children):basis[c]|=1<<i
    targets=list(values)
    for mask in possibilities(w):
        q=0
        for state,rows in enumerate(basis):
            if mask>>state&1:q|=rows
        targets.append(q)
    return inputs,bits(targets or [0])


def columns(stage,codeword):
    k=stage.alphabet
    result=[]
    for mask in codeword:
        v=0
        for i in range(stage.count):
            if mask>>i&1:v|=((1<<k)-1)<<(k*i)
        result.append(v)
    return result


def active_ids(stage,basis):
    r=len(stage.ports)
    return tuple(range(r))+tuple(r+(v>>1)-1 for v in basis)


def groups(stage,options):
    counts=[0]
    ids=[]
    for b in options:
        require(belongs(stage.following,b),'invalid next-state code')
        ids.extend(active_ids(stage,b))
        counts.append(len(ids))
    return ints(counts),ints(ids)


def decode(stage,encoding,selections,material=False):
    require(belongs(stage.count,encoding),'invalid input code')
    pins,targets=alphabet(stage.symbol())
    inputs=bits(columns(stage,encoding)+list(pins))
    n=len(inputs)
    require(1<=n<=32 and len(targets)<=4096,'local decoder budget')
    starts,members=selections
    count=len(starts)-1
    require(starts.ndim==members.ndim==1 and count>=1 and starts.dtype==members.dtype==np.int32,
            'candidate groups')
    price=np.empty(count,np.int32)
    depth=np.empty(count,np.int32)
    cap=n+1+len(targets)*stage.rows if material else 0
    graph=np.empty((cap,4),np.int32)
    results=np.empty(len(targets),np.int32)
    used=native()(n,stage.rows,inputs,len(targets),targets,count,len(members),starts,members,
                  price,depth,cap,graph,results)
    require(used>0 and (not cap or used<=cap),'finite solver '+str(used))
    return price,depth,graph[:used],results


def prices(stage,left,right):
    book=groups(stage,right)
    z=[decode(stage,v,book)[:2] for v in left]
    return tuple(np.stack(x) for x in zip(*z))


def local(stage,left,right,graph,sources):
    table=groups(stage,(right,))
    price,depth,inst,ids=decode(stage,left,table,True)
    outputs=[int(ids[k]) for k in table[1]]
    # Materialize only the reached fraction of the decoder. A whole
    # truth library can contain many alternative non-output signals.
    lit=[0]+list(sources)+[2*i for i in stage.inputs]
    require(len(sources)==len(left),'missing input coordinates')
    base=len(lit)
    want={z>>1 for z in outputs}
    for j in range(len(inst)-1,base-1,-1):
        if j not in want:continue
        op,a,b,c=inst[j]
        require(1<=op<=3 and min(a,b,c)>=0 and max(a,b,c)<2*j,'decoder DAG')
        want.update(int(x)>>1 for x in (a,b,c))
    def get(v):
        val=lit[int(v)>>1]
        require(val is not None,'reachability')
        return val^(int(v)&1)
    cost=0
    for j,(op,a,b,c) in enumerate(inst[base:],base):
        if j not in want:
            lit.append(None)
            continue
        cell=[None,graph.AND,graph.XOR,graph.MUX][op]
        q=cell(get(a),get(b),get(c)) if op==3 else cell(get(a),get(b))
        lit.append(q)
        cost+=[0,3,6,7][op]
    require(cost==price[0],'decoder accounting')
    return tuple(map(get,outputs)),cost,int(depth[0])


def construct(chain,codes,original=None):
    require(len(codes)==len(chain.stages)+1 and codes[0]==codes[-1]==(),'interfaces')
    chain.validate()
    g=Graph(chain.pins)
    g.out=[None]*chain.outputs
    w=()
    bill=levels=0
    use=[]
    for i,t in enumerate(chain.stages):
        values,area,delay=local(t,codes[i],codes[i+1],g,w)
        bill+=area
        levels+=delay
        for port,v in zip(t.ports,values[:len(t.ports)],strict=True):g.out[port]=v
        w=values[len(t.ports):]
        use.append(area)
    require(all(v is not None for v in g.out),'unresolved output')
    g=g.prune()
    if original is not None:
        u=Universe(chain.order)
        require(u.load(original)==u.load(g),'failed full-support proof')
    return g,dict(units=bill,area_estimate=bill*.266,stages=use,delay_bound=levels,
                  aig=len(g.gates)-1-g.n,depth=max(g.level[v>>1] for v in g.out),
                  hash=sha(g.binary()),coordinates=sum(map(len,codes)),width=max(map(len,codes)))


def optimum(chain,book,bias=0.,matrices=None):
    """Exact layered optimization of the additive *decoder proxy only*."""
    require(len(book)==len(chain.stages)+1 and book[0]==book[-1]==((),),'interfaces')
    if matrices is None:matrices=[prices(t,book[i],book[i+1]) for i,t in enumerate(chain.stages)]
    before=[np.zeros(1)]
    path=[]
    W=[a+d*bias for a,d in matrices]
    for w in W:
        layer=before[-1][:,None]+w
        path.append(layer.argmin(0))
        before.append(layer.min(0))
    best=before[-1].item()
    route=[0]
    after=[np.zeros(1)]
    for w,p in zip(W[::-1],path[::-1],strict=True):
        route.append(int(p[route[-1]]))
        after.append((w+after[-1][None,:]).min(1))
    route.reverse()
    after.reverse()
    result=[book[i][a] for i,a in enumerate(route)]
    regrets=[x+y-best for x,y in zip(before,after,strict=True)]
    require(all(abs(r[j])<1.e-6 and min(r)>=-1.e-6 for r,j in zip(regrets,route,strict=True)),
            'program reconstruction')
    return result,best,regrets

