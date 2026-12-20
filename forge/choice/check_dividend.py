"""Test integer lower bounds versus all extractions, then check derivatives."""
import numpy as np
from itertools import product
from dividend import Graph,UNIT,fixed,allocate,verify,search

def example(n,r):
    m=2*n
    start=np.arange(0,m+1,2,dtype=np.int32)
    pair=np.array([[-1,-1] if j==0 else r.choice(j+1,size=2,replace=False)-1
                   for j in range(n) for _ in range(2)],np.int32)
    roots=np.zeros(n,np.int32)
    roots[n-1]=1
    if n>3:roots[n//3]=1
    price=r.uniform(.1,2.3,m)
    return Graph((start,pair,roots,price,start[:-1].copy(),np.zeros((m,7))))

def brute(g,choice):
    def reach(row,live):
        if row<0 or row in live:return
        live.add(row)
        a,b=g.pair[choice[row]]
        reach(a,live)
        reach(b,live)
    used=set()
    for row in np.flatnonzero(g.roots):reach(row,used)
    return sum(fixed(g.price[choice[k]]) for k in used)

def check():
    r=np.random.default_rng(5973)
    compared=differences=0
    for n in range(1,10):
        for j in range(6):
            g=example(n,r)
            oracle=min(brute(g,q) for q in product(*(range(a,b) for a,b in zip(g.start,g.start[1:]))))
            compared+=2**n
            z=r.normal(size=g.k)
            for tau in (0.,.02,.5):
                info=g.evaluate(z,tau)
                bill=allocate(g,info.split)
                lower=verify(g,bill)
                assert 0<=lower<=oracle
                assert info.bound*UNIT<=oracle+n+1.e-5
                if not tau:
                    assert 0<=info.bound*UNIT-lower+1.e-6<=g.k+g.n+1.e-5
                if len(bill):
                    try:verify(g,[v+10**12 for v in bill])
                    except ArithmeticError:pass
                    else:raise AssertionError('invalid bound accepted')
                for index in range(g.k):
                    h=1.e-5
                    zz=z.copy()
                    zz[index]+=h
                    a=g.evaluate(zz,tau).bound
                    zz[index]-=2*h
                    b=g.evaluate(zz,tau).bound
                    if abs((a-b)/(2*h)-info.gradient[index])>1.e-6:
                        raise ArithmeticError('derivative')
                    differences+=1
            plan,point,report=search(g,z)
            assert brute(g,plan)>=oracle
            assert verify(g,allocate(g,point.split))<=oracle
            assert report['objective']<=report['start']+1.e-7
    print('Checked',compared,'complete extractions and',differences,'finite differences')
if __name__=='__main__':check()
