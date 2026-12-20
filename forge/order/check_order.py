"""Slow, independent table indexing and exhaustive search for tiny cases."""
from cofactors import ROOT,split,walk,trail,solve,records,gather,axes,project,construct,canonical
import random,itertools,sys,numpy as np
sys.path.append(str(ROOT/'agent'))
from graph import Graph

def direct(n,x,j,bit):
    return sum((x>>k&1)<<out for out,k in enumerate(t for t in range(1<<n) if t>>j&1==bit))

def check():
    from axis_model import inputs,Exchange,rank,torch,search
    from play_order import sift,plan
    from problems import identity
    rng=random.Random(731)
    torch.manual_seed(67)
    torch.set_num_threads(1)
    amount=0
    for n in range(2,9):
        mask,bits=axes(n)
        for repeat in range(6):
            pool=list(bits)
            for i in range(90):
                a,b=rng.sample(pool,2)
                pool.append(rng.choice([a&b,a|b,a^b,a&~b,(a^mask)&b]))
            roots=[0,mask,pool[-1],pool[-1]^mask,*rng.sample(pool,9)]
            for j in range(n):
                for x in roots:
                    assert project(x,j,n)==(direct(n,x,j,0),direct(n,x,j,1))
            cost=records(n,roots,True)
            np.testing.assert_array_equal(gather(cost,0),records(n,roots))
            values,q=solve(cost)
            for j in range(n):
                k,sub=split(n,roots,j)
                assert k==cost[0,j,14] and len(sub)==cost[0,j,13]
                if n>=4 and sub:
                    np.testing.assert_array_equal(gather(cost,1<<j),records(n-1,sub))
            if n<=5:
                best=[1<<30]*n
                for route in itertools.permutations(range(n)):
                    score=trail(n,roots,route)
                    assert score==walk(cost,route)
                    best[route[0]]=min(best[route[0]],score)
                    amount+=1
                assert q[0].tolist()==best and values[0]==min(best)
            order=rng.sample(range(n),n)
            graph=Graph(n)
            graph.out=construct(graph,[2*i+2 for i in range(n)],roots,order)
            graph.out.extend([2*i+2 for i in range(n)])
            if repeat==1 and n>=4:
                permutation=rng.sample(range(n),n)
                p=[int(i) for i in permutation]
                shuffled=[]
                for y in roots:
                    value=0
                    for j in range(1<<n):
                        t=sum(((j>>axis)&1)<<dest for axis,dest in enumerate(p))
                        value|=(y>>t&1)<<j
                    shuffled.append(value^mask)
                assert identity(n,canonical(n,roots))==identity(n,canonical(n,shuffled))
                a=records(n,roots)
                b=records(n,shuffled)
                np.testing.assert_array_equal(b,a[[0]+[i+1 for i in p]][:,p])
                for mode in ('paired','local','linear'):
                    net=Exchange(mode=mode)
                    x=net(*inputs(torch.from_numpy(a[None])))
                    y=net(*inputs(torch.from_numpy(b[None])))
                    torch.testing.assert_close(x[:,p],y)
                for method in ('size','swap','support','influence','lookahead','natural'):
                    order=plan([cost],method)[0]
                    path,price,_=search(n,roots,method)
                    assert price==walk(cost,order)==trail(n,roots,path)
                    refined,scores=sift(cost,order)
                    assert values[0]<=walk(cost,refined)<=price
            m,_,outputs=graph.tables(graph.out)
            assert m==mask and outputs[:-n]==roots
            assert walk(cost,order)==trail(n,roots,order)
    from reorder import bind
    for n in (6,8,12):
        m,x=axes(n)
        pins=[k*2+2 for k in range(n)]
        for trial in range(8):
            src=Graph(n)
            pool=pins.copy()
            for _ in range(90):
                a,b,c=rng.sample(pool,3)
                pool.append(rng.choice([src.AND(a^1,b),src.XOR(b,c),src.MUX(c,b,a)]))
            src.out=rng.sample(pool[6:],9)+pins
            src=src.prune()
            target=src.tables(src.out)[-1]
            for k in (4,6):
                h,stats=bind(src,'swap',capacity=k,stages=trial%3*3)
                assert target==h.tables(h.out)[-1]
    print('Cofactor, multi-output reconstruction and',amount,'exhaustive ordering checks passed.')

if __name__=='__main__':check()
