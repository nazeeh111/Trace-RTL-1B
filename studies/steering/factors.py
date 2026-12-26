"""Schedule expansions over complement-normalized cofactor matrices."""
from routing import C,HERE,Path,np,sha,actions,layout,lru_cache,version,check
from dataclasses import dataclass

# Columns 0:4 are unscaled equivalent cell costs, not measurements.
# Next 24 are features for a proposed stage. Columns 28:42 and 42:56
# describe the successor and predecessor. Last 8 are shape features.
DIM=64
NATIVE=56


def signature():
    return sha(Path(__file__).read_bytes()+(HERE/'factors.cpp').read_bytes()+version().encode())


@lru_cache(None)
def engine():
    lib=C.CDLL(str(HERE/'_factors.so'))
    ints=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    floats=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    lib.expand_bus.argtypes=[C.c_int,C.c_int,ints,C.c_int,ints,ints,ints,floats]
    lib.expand_bus.restype=C.c_int
    return lib


@lru_cache(4096)
def pack(n,opts):
    b=np.array([[cut.bit_count(),change.bit_count()] for cut,change in opts],np.int32)
    order=np.stack([layout(n,*a)[2].reshape(-1) for a in opts])
    ext=np.concatenate(([0],np.cumsum(1<<(n-b[:,0])))).tolist()
    z=np.zeros((len(opts),8),np.float32)
    z[:,0]=n/9
    z[:,1]=b[:,0]/3
    z[:,2]=b[:,1]/n
    z[:,3:6]=b[:,:1]==np.arange(1,4)
    z[:,6]=b[:,1]!=0
    return b,order,ext,z


@lru_cache(32)
def plain(n):
    return tuple(move for move in actions(n) if move[1]==0)


@dataclass
class Options:
    moves:tuple
    x:np.ndarray
    children:list

    def take(self,move):
        index=self.moves.index(tuple(move))
        return self.x[index],self.children[index]


def expand(rows,opts=None):
    h,w=rows.shape
    n=h.bit_length()-1
    check(1<=n<=9 and h==1<<n and 1<=w<=512 and rows.dtype==np.int32,'shape')
    if opts is None:opts=actions(n)
    check(0<len(opts)<=256,'options')
    b,order,ext,z=pack(n,opts)
    future=np.empty((ext[-1],w),np.int32)
    native=np.empty((len(opts),NATIVE),np.float32)
    ok=engine().expand_bus(n,w,np.ascontiguousarray(rows),len(opts),b,order,future,native)
    check(ok==1,'expansion error')
    x=np.empty((len(opts),DIM),np.float32)
    x[:,:NATIVE]=native
    x[:,NATIVE:]=z
    x[:,-1]=np.log2(w+1)/8
    return Options(opts,x,[future[i:j] for i,j in zip(ext,ext[1:])])


def path(t,plan):
    rows=t.data
    result=[]
    for step in plan:
        node=expand(rows,(tuple(step),))
        rows=node.children[0]
        result.append(node.x[0])
    check(len(rows)==1,'incomplete plan')
    return np.stack(result)


def normalized(x):
    """Convert analytic charges to log features. Never mutate a ledger."""
    y=x.copy()
    y[...,:4]=np.log1p(y[...,:4])/10
    return y


def canonical(rows):
    ids={}
    def remap(x):
        if x<=1:return x
        return ids.setdefault(x>>1,2*(len(ids)+1))^(x&1)
    return tuple(map(remap,rows.reshape(-1).tolist()))


def brute(rows,move):
    """Independent row expansion for transition tests."""
    size=len(rows).bit_length()-1
    cut,change=move
    alt=np.zeros_like(rows)
    left=sorted(i for i in range(size) if cut>>i&1)
    rest=sorted(set(range(size))-set(left))
    def recover(value):
        arm=sum((value>>j&1)<<i for i,j in enumerate(left))
        value^=change if arm else 0
        return sum((value>>j&1)<<i for i,j in enumerate(rest))*(1<<len(left))+arm
    for i,row in enumerate(rows):alt[recover(i)]=row
    seen={}
    bound=int(rows.max())>>1
    def joint(vals):
        if len(set(vals))==1:return vals[0]
        flip=vals[0]&1
        key=tuple(v^flip for v in vals)
        return seen.setdefault(key,2*(bound+1+len(seen)))^flip
    return np.array([[joint(v) for v in block] for block in
           alt.reshape(-1,1<<len(left),rows.shape[1]).transpose(0,2,1).tolist()],np.int32)


def test():
    from tablegen import create,FAMILIES
    from routing import mutate
    import random,time
    rng=random.Random(316)
    cpu=time.process_time()
    total=cases=0
    examples=[create(f,i) for i in range(6) for f in FAMILIES['train']]
    for t in examples:
        if t is None:continue
        init=t.data
        cases+=1
        for move in mutate(t.selectors,rng):
            opts=expand(init)
            x=opts.x
            check(np.isfinite(x).all() and np.all(x>=0),'finite features')
            check(np.allclose(x[:,0],x[:,1:4].sum(1)),'cost')
            check(np.allclose(x[:,4:7].sum(1),1),'partition')
            check(np.allclose(x[:,42:56],x[0,42:56]),'shape')
            for a,y in zip(opts.moves,opts.children,strict=True):
                check(np.array_equal(y,brute(init,a)),'wrong symbol')
                total+=1
            init=opts.take(move)[1]
        # Equivalent axial subspaces have the same residual equality and complement classes.
        for n in range(2,min(4,t.selectors)+1):
            direct=t.data
            reverse=t.data
            for j in range(n):
                direct=expand(direct,((1,0),)).children[0]
                reverse=expand(reverse,((1<<(n-j-1),0),)).children[0]
            check(canonical(direct)==canonical(reverse),'quotient')
    print('verified',cases,total,round(time.process_time()-cpu,3))


if __name__=='__main__':test()
