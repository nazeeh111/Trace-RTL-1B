"""Exact change in reachable cell area for every one-instruction edit."""
from actions import Network,INV,np,check,sys,examples,cpu,itertools,HERE
from functools import lru_cache
import ctypes as C

@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'reprice.so'))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    lib.refine.argtypes=[C.c_int,C.c_int,i,i,C.c_int,C.c_int,i,i,C.c_int,f,C.c_double,i,i]
    lib.refine.restype=C.c_int
    return lib

class Schedule:
    def __init__(self,a):
        self.a=a
        self.offset=np.cumsum([0]+list(map(len,a.choices)),dtype=np.int32)
        self.ops=np.zeros((a.count,9),np.int32)
        self.owner=np.repeat(np.arange(a.n,dtype=np.int32),np.diff(self.offset))
        for j,op in enumerate(itertools.chain.from_iterable(a.choices)):
            k=len(op.pins)
            self.ops[j,:3+k]=[op.phase,op.area,k,*op.pins]
        self.out=np.array(a.roots,dtype=np.int32)
        self.zero=np.zeros(a.count,np.float32)
        self.seed=np.array(a.seed,np.int32)
        self.ranges=np.arange(1,a.n)

    def pack(self,selection):
        sel=np.asarray(selection)
        check(sel.shape==(self.a.n,) and sel.dtype.kind in 'iu','action shape')
        check((sel>=0).all() and (sel[1:]<np.diff(self.offset)[1:]).all(),'action index')
        return np.ascontiguousarray(sel+self.offset[:-1],dtype=np.int32)

    def update(self,selection,cmd=0,penalty=None,power=1.):
        picks=self.pack(selection)
        a=self.a
        bump=self.zero if penalty is None else np.ascontiguousarray(penalty,np.float32)
        check(bump.shape==self.zero.shape and np.isfinite(bump).all(),'invalid preferences')
        delta=np.empty(a.count,dtype=np.int32)
        refs=np.empty(a.n*2,dtype=np.int32)
        value=native().refine(a.n,a.count,self.offset,self.ops,INV,len(self.out),self.out,picks,cmd,bump,power,delta,refs)
        check(value>=0,'invalid program')
        return value,picks-self.offset[:-1],delta,refs

    def descend(self,sel,rounds=4,first=-1):
        for j in range(rounds):
            v,new,_,_=self.update(sel,first if j%2==0 else -first)
            if np.array_equal(new,sel):break
            sel=new
        return v,sel

    def verify(self,sel):
        val,refs=self.a.walk(sel)
        x,selected,d,r=self.update(sel)
        check(x==val and np.array_equal(r[2:],refs[2:]) and np.array_equal(sel,selected),'native replay')
        return val

    def teacher(self,seed,*,walks=8,rounds=4):
        rng=np.random.default_rng(seed)
        raw,x=self.descend(self.seed,rounds)
        flow=self.seed
        vals=[(raw,x)]
        for weight in (.75,1.,.5,1.2):
            _,flow,_,_=self.update(flow,2,power=weight)
            vals.append(self.descend(flow,rounds))
        best,plan=min(vals,key=lambda t:t[0])
        first=best
        for i in range(walks):
            noise=np.float32(rng.standard_normal(self.a.count)*[.6,1.,2.,.4][i%4])
            init=plan if i%5<3 else self.seed
            _,trial,_,_=self.update(init,1 if i%2 else -1,noise)
            amount,trial=self.descend(trial,rounds,first=(-1 if i%2 else 1))
            if amount<best:best,plan=amount,trial
        check(best==self.verify(plan),'teacher reconstruction')
        return plan,dict(baseline=self.a.source,rebuild=self.a.walk(self.seed)[0],
                         descend=raw,area_flow=first,teacher=best)

def test(s,seed=55):
    sel=s.seed.copy()
    rng=np.random.default_rng(seed)
    for j in range(8):
        v=s.verify(sel)
        x,_,delta,refs=s.update(sel)
        for k in rng.integers(s.a.count,size=12):
            i=s.owner[k]
            if not refs[i*2]+refs[i*2+1]:continue
            copy=sel.copy();copy[i]=k-s.offset[i]
            check(s.a.walk(copy)[0]-x==delta[k],'cost change')
        val,sel,_,_=s.update(sel,(-1,1,2)[j%3])
        if j%3!=2:check(val<=v,'nonmonotone exact sweep')
        s.verify(sel)

if __name__=='__main__':
    t=cpu()
    for key,kind,_,net in itertools.islice(examples(sys.argv[1],'train'),int(sys.argv[2])):
        a=Network(net)
        s=Schedule(a)
        if key[0]<20:test(s)
        start=cpu()
        sel,record=s.teacher(key[0],walks=int(sys.argv[3]))
        print(*key,kind,a.n,*record.values(),round(cpu()-start,5),round(cpu()-t,3),flush=True)
