"""Native evaluation of switched binary completions, with independent checks."""
from bijection import construct,revision,uniform,sha,Path,summary,risk,check,np,lru_cache,code as grammar
import ctypes as C
import time


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_suffix('.cpp').read_bytes()+grammar().encode())


@lru_cache(None)
def engine():
    fn=C.CDLL(str(Path(__file__).with_name('_swap_eval.so'))).swap_values
    array=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    fn.argtypes=[C.c_int]*3+[array]+[C.c_int]*3+[array,array]
    fn.restype=C.c_int
    return fn


def simulate(t,pivot,perms,reverse=False):
    matrix=np.ascontiguousarray(perms,np.int32)
    check(matrix.ndim==2 and len(matrix) and matrix.shape[1]==len(t.data)//2,'permutation shape')
    out=np.empty((len(matrix),7),np.int32)
    y=engine()(t.inputs,t.selectors,t.width,np.ascontiguousarray(t.data),pivot,int(reverse),
               len(matrix),matrix,out)
    check(y==1 and np.min(out)>=0,'invalid permutation evaluation')
    return out


def compare(t,pivot,p,rev,entry):
    g,m=construct(t,pivot,p,rev,uniform(t.selectors-1))
    v=summary(g)
    expected=[v['size'],v['depth'],v['mux'],v['fan'],risk(v),m['decoder'],m['gates']]
    check(expected==list(entry),'native and reference disagree '+str((expected,list(map(int,entry)))))
    return m['graph']


def test():
    from tablegen import FAMILIES,create
    rng=np.random.default_rng(1717)
    tested=units=bad=0
    started=time.process_time()
    native=0.
    for family in FAMILIES['train']:
        for i in range(8):
            t=create(family,i)
            if t is None:continue
            size=len(t.data)//2
            pivot=i%t.selectors
            orders=[list(range(size)),list(reversed(range(size)))]
            orders.extend([rng.permutation(size).tolist() for _ in range(24)])
            for rev in [False,True]:
                start=time.process_time()
                values=simulate(t,pivot,orders,rev)
                native+=time.process_time()-start
                for j,perm in enumerate(orders):
                    if j<4 or j==len(orders)-1:
                        compare(t,pivot,perm,rev,values[j])
                        tested+=1
                units+=len(orders)
            orders[-1][0]=orders[-1][1]
            try:simulate(t,pivot,orders)
            except ValueError:bad+=1
            else:raise ValueError('repeated partner accepted')
    print('checked',tested,units,bad,native,time.process_time()-started)


if __name__=='__main__':test()
