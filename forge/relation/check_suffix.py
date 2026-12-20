"""Compare the native teacher to an independent unpruned search."""
from completions import optimal,np,address
from specification import axes,step,Problem,signal,parts
from search import terminal
from itertools import combinations
import random,time

def actions(n):
    return [(i,j,k) for i,j in combinations(range(n),2) for k in range(5)]

def brute(x,p,horizon):
    def end(cols):
        # Independently allow both output assignments to use the same signal.
        pairs=[0,p.mask]
        for v in cols:pairs.extend((v,p.mask^v))
        return any(p.valid(a,b) for a in pairs for b in pairs)
    ans=np.full(len(actions(len(x))),255,np.uint8)
    if end(x):return 0,ans
    layer=[(x,None,0)]
    for depth in range(1,horizon+1):
        next_layer=[];found=False
        for cols,ix,nxor in layer:
            for pos,(i,j,k) in enumerate(actions(len(cols))):
                current=cols+(step(i,j,k,cols,p.mask),)
                idx=pos if ix is None else ix
                cost=nxor+int(k==4)
                if end(current):
                    if depth==1:return 1,ans
                    found=True
                    ans[idx]=min(ans[idx],cost)
                if depth<horizon:next_layer.append((current,idx,cost))
        if found:return depth,ans
        layer=next_layer
    return -1,ans

def main():
    r=random.Random(290)
    cases=0
    for n,horizon,count in [(2,3,9),(3,2,28),(3,3,2)]:
        m,x=axes(n)
        for k in range(count):
            a,b=r.randrange(m+1),r.randrange(m+1)
            allowed=parts(a,b,m)
            if k%2:allowed=tuple(q|(r.getrandbits(1<<n)&r.getrandbits(1<<n)) for q in allowed)
            p=Problem(x,allowed,m)
            t,y=optimal([(x,p)],horizon)
            ref,w=brute(x,p,horizon)
            if t[0]!=ref or not np.array_equal(y[0],w):
                raise AssertionError((n,k,allowed,ref,t,w,y))
            cases+=1
    # Validate all 1..4-word layouts, including non-contiguous masks
    # and cases whose two answers must be constructed independently.
    for n in range(3,9):
        m,x=axes(n)
        for k in range(5):
            if k%2:
                m0=m&~(r.getrandbits(1<<n)&r.getrandbits(1<<n))
            else:m0=m
            u=tuple(v&m0 for v in x)
            z=step(0,n-1,k,u,m0)
            w=step(1,n-2 if n>=4 else 2,4-k,u,m0)
            p=Problem(u,parts(z,w,m0),m0)
            cost,y=optimal([(u,p)],2)
            raw=terminal([(u,p)])[0]
            if raw[2]>=-1:
                assert cost[0]==int(raw[2]>=0)
            else:
                after=terminal([(u+(step(i,j,q,u,m0),),p) for i,j,q in actions(n)])
                assert cost[0]==2 and np.array_equal(y[0]<255,[q[2]>=-1 for q in after])
            cases+=1
    for n in range(4,9):
        m,x=axes(n)
        # The first and third gates are independent. Both topological
        # orders, and all other optimal first actions, must remain legal.
        a=(x[0]^x[1])&x[2];b=x[n-2]&x[n-1]
        p=Problem(x,parts(a,b,m),m)
        t,y=optimal([(x,p)])
        assert t[0]==3 and y[0,4]==1 and y[0,-5]==1
        cases+=1
    print(cases,'native minimum-length and first-action tests passed')

if __name__=='__main__':main()
