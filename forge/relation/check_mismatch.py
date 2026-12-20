"""Exhaust independent decoder families and compare each error count."""
from mismatch import distance,np
from specification import axes,step,Problem,parts
import random,itertools,math

def actual(rows,z,r,mask,skip):
    # Evaluate by explicit output truth vectors, not histogramming labels.
    def err(u,v):
        return sum((a&~b).bit_count() for a,b in zip(parts(u,v,mask),r,strict=True))
    def wired(u,v):
        return min(err(a,b) for x,y in ((u,v),(v,u)) for a in (x,x^mask) for b in (y,y^mask))
    def lut(u,v):
        cols=parts(u,v,mask)
        return sum(min((c&~allowed).bit_count() for allowed in r) for c in cols)
    costs=[]
    for k,w in enumerate((0,*rows)):
        value=wired(z,w)
        affine=min(value,wired(z,z^w),wired(w,z^w))
        if k==1:
            # For two bits the affine bijections exhaust all permutations.
            exact=min(sum((c&~allowed).bit_count() for c,allowed in zip(parts(z,w,mask),q))
                      for q in itertools.permutations(r))
            assert affine==exact
        y=min([value]+[wired(z,step(0,1,h,(z,w),mask)) for h in range(5)])
        costs.append([value,affine,lut(z,w),y])
    stat=[]
    total=max(1,(mask&~(r[0]&r[1]&r[2]&r[3])).bit_count())
    for c in zip(*costs):
        stat.extend([min(c)/total,min(v for k,v in enumerate(c) if k-1 not in skip)/total,
                     sum(c)/(total*len(c)),c.count(0)/len(c),sum(v<=1 for v in c)/len(c),
                     math.log1p(min(c))/math.log1p(total)])
    allowed=[]
    for u in (z,z^mask):
        for v in (1,2):
            free=r[0]|r[v]
            high=r[v^3]|r[3]
            allowed.append((mask&~((u&high)|(~u&free))).bit_count())
    use=mask&~(r[0]&r[1]&r[2]&r[3])
    stat.extend([costs[0][0]/total,costs[0][2]/total,min(allowed)/total,
                 min((use&z).bit_count(),(use&~z).bit_count())/total])
    return stat

def check():
    rng=random.Random(209)
    count=0
    for n in (2,3,4,5,6,7,8):
        full,cols=axes(n)
        for variant in range(4):
            m=full if variant<2 else full&~(rng.getrandbits(1<<n)&rng.getrandbits(1<<n))|1
            x=tuple(c&m for c in cols)
            r=parts(rng.getrandbits(1<<n)&m,rng.getrandbits(1<<n)&m,m)
            if variant==3:r=(m,)*4
            elif variant:r=tuple(c|(m&rng.getrandbits(1<<n)) for c in r)
            flip=(r[1],r[3],r[0],r[2])
            a,b=distance([(x,Problem(x,q,m)) for q in (r,flip)])
            np.testing.assert_array_equal(a,b)
            ref=[]
            for i,j in itertools.combinations(range(n),2):
                for op in range(5):
                    ref.append(actual(x,step(i,j,op,x,m),r,m,{i,j}))
            np.testing.assert_allclose(a,ref,atol=1.e-6,rtol=1.e-6)
            count+=len(ref)
    print('Exhaustive agreement for',count,'gate decisions and all 28 distances')
if __name__=='__main__':check()
