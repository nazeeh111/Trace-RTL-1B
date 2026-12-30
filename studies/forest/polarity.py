"""Replicated gate-polarity search and independent brute force checks."""
from terminals import (Path,sys,HERE,Solution,C,np,check,sha,cpu,lru_cache)
sys.path.insert(0,str(HERE))
from cost_source import generate
from phase import prices,map_all
from cell_labels import implementations
import itertools,random


def code():return sha(Path(__file__).read_bytes()+generate().encode())


@lru_cache(1)
def dll():
    lib=C.CDLL(str(HERE/'_cost.so'))
    buf=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.shared_phases.argtypes=[C.c_int,C.c_int,buf,buf,buf]
    lib.shared_phases.restype=C.c_int
    return lib


def cost(batch,width=4):
    if not batch:return np.zeros(0,np.int32)
    n=len(batch)
    data=np.zeros((n,34),np.int32)
    for i,(k,z) in enumerate(batch):
        values=[k,len(z.gates),*z.roots,*(v for op in z.gates for v in op)]
        check(len(z.roots)==2 and len(values)==4+3*len(z.gates)<=34 and
            all(type(v)==int and -2<=v<=64 for v in values),'encoding')
        data[i,:len(values)]=values
    out=np.zeros((n,12),np.int32)
    fees=prices()
    check(dll().shared_phases(width,n,data,fees,out)==1,'polarity failed')
    return out[:,0].copy()


def reference(n,z,width):
    # Enumerate all truth-table implementations of each instruction.
    best=10**9
    fees=prices()
    for combo in itertools.product(*(implementations(k) for i,j,k in z.gates)):
        delivered=[0]*n
        dependence=[j<2 for j in range(n)]
        needs=set()
        total=0
        for (a,b,k),(u,v,p,c) in zip(z.gates,combo,strict=True):
            if u!=delivered[a]:needs.add(a)
            if v!=delivered[b]:needs.add(b)
            delivered.append(p)
            dependence.append(dependence[a] or dependence[b])
            total+=int(c)*(width if dependence[-1] else 1)
        for j in z.roots:
            if j>=0 and delivered[j//2]!=j%2:needs.add(j//2)
        total+=int(fees[0])*sum(width if dependence[j] else 1 for j in needs)
        best=min(total,best)
    return best


if __name__=='__main__':
    t=cpu()
    rng=random.Random(45091)
    batch=[]
    for size in range(11):
        for i in range(100):
            n=rng.randint(2,10)
            ops=[]
            for j in range(size):
                a,b=sorted(rng.sample(range(n+j),2))
                ops.append((a,b,rng.randint(0,4)))
            roots=tuple(rng.randrange(-2,2*(n+size)) for _ in range(2))
            batch.append((n,Solution(tuple(ops),roots)))
    check(np.array_equal(cost(batch,1),map_all(batch)[:,0]),'unit cost')
    tested=0
    for width in (1,4,19):
        q=cost(batch,width)
        for (n,z),price in zip(batch,q,strict=True):
            if len(z.gates)<=3 or len(z.gates)==4 and n==4:
                check(reference(n,z,width)==price,'replication price')
                tested+=1
    print('unit',len(batch),'replicated',tested,'cpu',cpu()-t)
