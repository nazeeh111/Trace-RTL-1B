"""Check optimistic per-clause bounds, preserving every feasible prefix."""
from obligations import (Path,sha,require,code as verifier,C,ptr,HERE,lru_cache,read_ledger,Library,
             encode,score,np,torch,STOP,PINS,MAX,time,argparse)


def code():return sha(Path(__file__).read_bytes()+(HERE/'optimism.cpp').read_bytes()+verifier().encode())


@lru_cache(1)
def native():
    f=C.CDLL(str(HERE/'_optimism.so')).optimistic3
    f.argtypes=[C.c_int]*5+[C.c_void_p]*3
    f.restype=C.c_int
    return f


def inspect(prefix,x,legal,limit=MAX):
    require(x.ndim==3 and x.shape[2]==4 and x.dtype==np.uint64 and
            prefix.ndim==2 and prefix.dtype==np.uint8 and legal.dtype==np.uint16
            and legal.shape==(len(x),) and len(prefix)==len(x),'bounds')
    fixed=legal.copy()
    result=native()(len(x),x.shape[1],prefix.shape[1],limit,PINS,*ptr(x,prefix,fixed))
    require(result==len(x),'invalid input')
    return fixed


def valid(a):
    torch.set_num_threads(1)
    q,labels,_=read_ledger(a.data,a.lib)
    book=Library.read(a.lib)
    ids=np.random.default_rng(2987).permutation(np.flatnonzero(labels[:,2]==1))[:a.sample]
    t=time.process_time()
    x=q[ids]
    y=np.array([encode(book.rows[j].form) for j in labels[ids,1]],np.uint8)
    checks=before=after=0
    native()
    for j in range(y.shape[1]):
        prefix=np.ascontiguousarray(y[:,:j])
        _,_,choices,_=score(prefix,x)
        can=inspect(prefix,x,choices)
        require(np.all((can>>y[:,j])&1),'teacher pruned')
        active=choices!=(1<<STOP)
        checks+=int(active.sum())
        before+=sum(int(k).bit_count() for k in choices[active])
        after+=sum(int(k).bit_count() for k in can[active])
    print('checks',checks,before,after,round(time.process_time()-t,3),code())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lib',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--sample',type=int,default=4257)
    valid(p.parse_args())

