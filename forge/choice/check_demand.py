"""Compare demand derivatives with finite differences and corner enumeration."""
import numpy as np
import itertools,random
from demand import demand,optimize
from unify import Arena,Graph
from extract import flow,realize
from collections import Counter

def gradient():
    rng=np.random.default_rng(587)
    passed=0
    # Includes parents with multiple arms sharing a child and parents
    # that are also output drivers. Every hard vertex has exact demand.
    for nodes in range(3,10):
        n=nodes
        start=np.arange(0,2*n+1,2,dtype=np.int32)
        pair=np.array([[-1,-1] if k==0 else rng.choice(np.arange(-1,k),size=2,replace=False)
                    for k in range(n) for _ in range(2)],np.int32)
        price=rng.uniform(.1,3.,2*n)
        roots=np.zeros(n,np.int32);roots[[-1,n//2]]=1
        args=start,pair,roots,price
        z=rng.uniform(.1,.9,n)
        q=np.stack([z,1.-z],1).flatten()
        value,grad,_=demand(*args,q)
        for k in range(n):
            v=np.zeros(2*n);v[2*k:2*k+2]=1.,-1.
            h=1.e-6
            approx=(demand(*args,q+h*v)[0]-demand(*args,q-h*v)[0])/(2*h)
            assert abs(approx-grad@v)<1.e-6
            passed+=1
        for sample in itertools.product([0,1],repeat=n):
            ix=np.arange(n)*2+np.array(sample)
            q=np.zeros(2*n);q[ix]=1.
            value,_,p=demand(*args,q)
            expected=roots.copy()
            for j in range(n-1,-1,-1):
                if expected[j]:
                    for a in pair[ix[j]]:
                        if a>=0:expected[a]=1
            assert np.array_equal(p,expected) and abs(value-price[ix]@expected)<1.e-7
            passed+=1
    return passed

def programs():
    rng=random.Random(74)
    counters=Counter()
    for _ in range(24):
        n=rng.randint(5,11)
        leaves=[k*2 for k in range(1,n+1)]
        requests=[rng.sample(leaves,rng.randint(4,n)) for _ in range(8)]
        pool=Arena(n)
        try:
            for j in range(5):
                g=Graph(n)
                for i,cols in enumerate(requests):
                    live=list(cols)
                    rng.shuffle(live)
                    while len(live)>1:
                        a,b=live.pop(),live.pop()
                        y=(g.AND if i%2 else g.XOR)(a,b)
                        live.insert(rng.randrange(len(live)+1),y)
                    g.out.extend(live)
                g=g.prune()
                truth=g.tables(g.out+leaves)[2]
                pool.insert(g,str(j))
            for rate in (.15,.8):
                prior=flow(pool,rate)
                for fixed in (True,False):
                    chosen,info=optimize(pool,prior,rate,.12,anchor=fixed)
                    h,bad=realize(pool,chosen)
                    assert not bad and h.tables(h.out+leaves)[2]==truth
                    assert info['final']<=info['initial']+1.e-6
                    counters.update(tested=1,improved=int(info['final']<info['initial']-1.e-6),
                        changed=info['changed'])
        finally:pool.close()
    assert counters['improved']>0
    return counters

if __name__=='__main__':print('demand',gradient(),'extractions',dict(programs()))
