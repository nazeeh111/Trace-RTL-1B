"""Exhaustively check small edge assignments and sample larger problems."""
from treeplex import (Instance,Search,Counter,analyze,library,validate,require,
                     time,sha,raw,program)
from symbols import basis,semantic,Graph,implement
from check_states import simulate
import random


def brute(c,u,z,lib):
    if u.bit_count()==1:return 0
    return min(lib.cost[c.masks(a,b,x,y,z)]+brute(c,a,x,lib)+brute(c,b,y,lib)
               for a,b in c.splits[u] for x in c.orientations(a) for y in c.orientations(b))


def exercise(expr,inst):
    # One lane with disjoint global and local input variables. Correct
    # also for repeated variables by Boolean substitution.
    c=inst
    g=Graph(c.d+c.m)
    data=[[2*i+2] for i in range(c.d)]
    controls=[2*(c.d+1+i) for i in range(c.m)]
    g.out=implement(g,expr,controls,data)
    for x in range(1<<g.n):
        v=simulate(g,x)
        a,b=c.rows[x>>c.d]
        require(not ((b if not v else a)>>(x% (1<<c.d))&1),'wrong compiled function')
    return 1<<g.n


def random_program(r,d,m):
    full,xs=basis(d)
    layers=[[x]*(1<<m) for x in xs]
    while len(layers)>1:
        left=layers.pop(r.randrange(len(layers)))
        right=layers.pop(r.randrange(len(layers)))
        out=[]
        for x,y in zip(left,right,strict=True):
            sel=r.randrange(16)
            v=0
            for j in range(4):
                if sel>>j&1:v|=(x if j&1 else full^x)&(y if j&2 else full^y)
            out.append(v)
        layers.append(out)
    return tuple((full^x,x) for x in layers[0])


def test():
    start=time.process_time()
    lib=library()
    r=random.Random(1713)
    data=Counter()
    for i in range(360):
        d,m=r.randrange(2,7),r.randrange(1,4)
        orig=random_program(r,d,m)
        c=Instance(d,m,orig)
        require(c.eligible,'missed tree')
        exact=None
        for choice in ['exact','neutral','myopic']:
            expr,detail=analyze(c,choice,lib,budget=2500000)
            if exact is None:
                exact=detail['cost']
                if c.root.bit_count() in (2,3,4) and m<=2:
                    require(brute(c,c.root,0,lib)==exact,'optimum')
                    data['exact']+=1
            else:require(detail['cost']>=exact,'domination')
            data[choice+'_total']+=detail['cost']
            data['trials']+=detail['trials']
            data['compiled']+=1
            data['inputs']+=exercise(expr,c)
            rebuilt=c.materialize(program(detail['trace']),lib)
            require(expr==rebuilt,'playback')
    print('PASS',dict(data),round(time.process_time()-start,3),flush=True)


if __name__=='__main__':test()
