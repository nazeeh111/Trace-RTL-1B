"""Differential tests for lifetime-based synthesis and cost labels."""
from lifetime import solve,Problem,axes,actions,check,independent,price,step,parts
from twins import example,eligible,solve as twin
import json
import numpy as np
import time
from collections import Counter


def residual(p,u):
    """Cross-check action credits with the independent depth-four enumerator."""
    children=[]
    slots=[]
    for slot,(i,j,k) in enumerate(actions(len(p.inputs))):
        z=step(i,j,k,p.inputs,p.mask)
        child=Problem((*p.inputs,z),p.allowed,p.mask)
        if eligible(child):
            children.append(child)
            slots.append((slot,int(k==4)))
    if not children:return 0
    d,x,_,_=twin(children)
    for (slot,charge),depth,xor in zip(slots,d,x,strict=True):
        check(depth in (4,-1),'short child')
        check(u[slot]==(charge+int(xor.min()) if depth==4 else 255),'fifth gate mask')
    return len(slots)


def test():
    start=time.process_time()
    counts=Counter()
    for n,size in ((2,30),(3,130),(4,64),(5,14),(6,8),(7,4),(8,3)):
        m,x=axes(n)
        batch=[example(n,i%6+1,473+i,i%3==0) for i in range(size)]
        for a,b in ((0,m),(x[0],x[1]^m),(x[0]^x[1],0),(x[0]&x[1],x[0]&x[1])):
            batch.append(Problem(x,parts(a,b,m),m))
        batch.extend((Problem(x,(m,m,m,m),m),Problem(x,(0,m,m,0),m)))
        d,u,v,w,s,last=solve(batch,4,5000000)
        check(-3 not in d,'unexpected cap')
        alt,y,z,_=twin(batch)
        short,sx,sc=price([(x,p) for p in batch],3)
        for i,p in enumerate(batch):
            k=int(d[i])
            counts['depth_%d'%k]+=1
            check(short[i]==(-1 if k>3 else k),'three-gate mismatch')
            if k in (2,3):
                check(np.array_equal(u[i],sx[i]) and np.array_equal(v[i],sc[i]),'short action labels')
            if alt[i]!=-2:
                check(alt[i]==k and np.array_equal(u[i],y[i]) and
                      np.array_equal(v[i],z[i]),'four-gate mismatch')
                counts['four_comparisons']+=1
            if k>0:
                check(independent(n,w[i].gates,w[i].roots)==v[i].min(),'independent price')
            check(not last[i],'cut status')
        capped=solve(batch,4,1)
        for i in np.where(capped[0]==-3)[0]:
            check(capped[5][i]>0 and capped[4][i,0]==2 and capped[3][i] is None
                  and (capped[1][i]==255).all() and (capped[2][i]==255).all(),'partial prices exposed')
            counts['cap']+=1
    for n in (3,4):
        batch=[example(n,6,836+i,i%3==0) for i in range(64)]
        d,u,*_=solve(batch,5)
        for i in np.where(d==5)[0][:3]:
            counts['residual_checks']+=residual(batch[i],u[i])
    # Both roots have disjoint, indispensable supports. At n-2 gates
    # every binary node must form part of a tree with no fanout.
    for n in (7,8):
        m,x=axes(n)
        a=x[0]^(x[1]&x[2])
        b=(x[3]&x[4])^(x[5]|x[6])
        if n==8:b&=x[7]
        p=Problem(x,parts(a,b,m),m)
        d,u,v,w,*_=solve([p],7)
        check(d[0]==n-2 and u.min()==2 and independent(n,w[0].gates,w[0].roots)==v.min(),'tree')
        counts['tree']+=1
    # A constant second output consumes a terminal. The first is
    # essential in all eight inputs, requiring at least seven gates.
    p=Problem(x,parts(a^b,0,m),m)
    d,u,v,w,*_=solve([p],7,9000000)
    check(d[0]==7 and u.min()==3,'deep tree')
    counts['tree']+=1
    check(counts['residual_checks'] and counts['cap'] and counts['depth_4'],'test coverage')
    print(json.dumps(dict(counts,seconds=time.process_time()-start),sort_keys=True))


if __name__=='__main__':test()
