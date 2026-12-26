"""Features of local changes to joint observability after one gate.

For each potential gate, intersect the allowed output sets on equal
remaining-input assignments. Repeat for each projection and their
parity. All 72 entries are available on an unlabelled problem.
"""
from lifetime import HERE,truth_rows,check,sha,actions,np,C,lru_cache
from pathlib import Path
import json
import time
import random

WIDTH=72


def code():
    return sha(b''.join((HERE/p).read_bytes() for p in ('lifetime.py','cofactor.py','cofactor.cpp')))


@lru_cache(None)
def native():
    api=C.CDLL(str(HERE/'_cofactor.so'))
    d=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    api.cofactors.argtypes=[C.c_int,C.c_int,d(np.uint8),d(np.float32),C.c_int]
    api.cofactors.restype=C.c_int
    return api


def features(batch):
    b=len(batch)
    check(1<=b<=1024,'batch')
    n=len(batch[0].inputs)
    check(2<=n<=8,'width')
    r=truth_rows(batch,n)
    out=np.empty((b,n*(n-1)*5//2,WIDTH),np.float32)
    check(r.shape==(b,1<<n) and native().cofactors(b,n,r,out,WIDTH)==1,'cofactor encoder')
    return out


def reference(p,i,j,k):
    """Slow independent implementation in terms of sets of output codes."""
    n=len(p.inputs)
    groups={}
    for row in range(1<<n):
        bits=[row>>a&1 for a in range(n)]
        x,y=bits[i],bits[j]
        z=x^y if k==4 else (x^(k&1))&(y^(k>>1))
        key=tuple(q for h,q in enumerate(bits) if h not in (i,j))
        values={h for h,u in enumerate(p.allowed) if u>>row&1}
        groups.setdefault(key,[]).append((x,y,z,values))
    result=[]
    def proj(r,t):
        return (r,r%2,r//2,(r%2)^(r//2))[t]
    def common(columns):return set.intersection(*columns) if columns else set()
    def fraction(x):return sum(x)/len(x)
    distances=[]
    for t in range(4):
        a={};b={}
        drop=[0,0];influence=[0,0]
        mismatch=[0,0]
        for key,rows in groups.items():
            cols=[(x,y,z,{proj(q,t) for q in s}) for x,y,z,s in rows]
            a[key],b[key]=[common([s for x,y,z,s in cols if z==h]) for h in (0,1)]
            for axis in (0,1):
                merged={}
                for x,y,z,s in cols:
                    merged.setdefault(((x,y)[axis],z),[]).append(s)
                drop[axis]+=any(not common(l) for l in merged.values())
                for h in (0,1):
                    influence[axis]+=not common([s for x,y,z,s in cols if (x,y)[axis]==h])
                if t:
                    mismatch[axis]+=sum((z^axis) not in s for x,y,z,s in cols)
        m=len(groups)
        if t:distances.extend(v/(4*m) for v in mismatch)
        loss=[not (a[r]&b[r]) for r in a]
        failed=[not (a[r] and b[r]) for r in a]
        result.extend([fraction(loss),fraction(loss)-fraction(failed),fraction(failed),
                      min(drop)/m,max(drop)/m,drop.count(0),not any(failed)])
        result.extend([fraction([len(z) for z in d.values()])/(4 if not t else 2) for d in (a,b)])
        result.append(sum(bool(common(list(z.values()))) for z in (a,b)))
        penalties=[]
        for axis in range(n-2):
            bad=0
            for row in a:
                if row[axis]:continue
                q=row[:axis]+(1,)+row[axis+1:]
                if a[row] and b[row] and a[q] and b[q]:
                    bad+=not ((a[row]&a[q]) and (b[row]&b[q]))
            penalties.append(bad*2/m)
        result.extend([min(penalties or [0]),max(penalties or [0]),fraction(penalties or [0]),
                       penalties.count(0),min(influence)/(2*m),max(influence)/(2*m)])
    return np.asarray([*result,n,k==4,k.bit_count() if k!=4 else 0,*distances[:4],min(distances[4:])])


def test():
    from twins import example
    rng=random.Random(414)
    start=time.process_time()
    checked=0
    speed={}
    for n in range(2,9):
        problems=[example(n,1+i%6,832+i,i%2==0) for i in range(12)]
        observed=features(problems)
        for p,row in zip(problems,observed,strict=True):
            for idx in rng.sample(range(len(row)),min(10,len(row))):
                q=reference(p,*list(actions(n))[idx])
                check(np.abs(q-row[idx]).max()<1.e-6,('reference mismatch',n,idx))
                checked+=1
        batch=problems*20
        t=time.process_time()
        for _ in range(6):features(batch)
        speed[n]=round(1.e6*(time.process_time()-t)/(6*len(batch)),3)
    print(json.dumps(dict(actions=checked,per_problem_us=speed,seconds=time.process_time()-start)))


if __name__=='__main__':test()
