from recourse import arrangement,ints,Counter,np,pack,inflate,unpack,require
from fabric import circuit,Chart
import time


def test():
    tic=time.process_time()
    rng=np.random.default_rng(902)
    checks=Counter()
    for family in ('channel','sticky','token','duel','packet','refresh','threshold'):
        for seed in range(3):
            g,o,v=circuit(family,seed)
            if not g.out:continue
            c=Chart(g,o,boundaries=v,profile='compact',style='stream',limit=4,audit=True)
            d=arrangement(c)
            f=inflate(unpack(pack(vars(d))))
            start=ints(c.baseline())+d.cols[:-1]
            selected=np.zeros(d.m)
            selected[start]=1
            obj,used,gradient=d.demand(selected)
            h,m=c.realize(d.plan(start))
            require(m['price']==obj and m['actions']==sum(used),'hard price')
            prob=rng.uniform(.05,1.,size=d.m)
            parent=d.level()
            prob/=np.bincount(parent,weights=prob)[parent]
            direction=rng.uniform(-1.,1.,size=d.m)
            direction-=(np.bincount(parent,weights=direction)/np.diff(d.cols))[parent]
            eps=1e-6
            diff=(f.demand(prob+eps*direction)[0]-f.demand(prob-eps*direction)[0])/(2.*eps)
            value,q,gradient=d.demand(prob)
            require(np.max(q)<=1.000001 and np.min(q)>=-1e-6 and
                    abs(diff-direction@gradient)<1e-5,'demand differentiation')
            info,program,alternatives=d.explore(start,steps=8,price=2.)
            for t,(base,chosen,changes) in enumerate(zip(info,program,alternatives,strict=True)):
                check,record=c.realize(d.plan(chosen))
                require(list(base[:2])==[record['price'],record['delay']],'wrong objective')
                test=np.flatnonzero(changes[:,0]>=0)
                for a in rng.choice(test,min(8,len(test)),replace=False):
                    tmp=chosen.copy()
                    tmp[parent[a]]=a
                    _,m=c.realize(d.plan(tmp))
                    require(m['price']==changes[a,0] and m['delay']==changes[a,1],'unfaithful action')
                    checks['replays']+=1
                checks['observations']+=len(test)
                if t+1<len(program):
                    node,arc=base[-2:]
                    require(node==parent[arc] and arc==program[t+1,node] and
                        np.all(changes[arc]==info[t+1,:2]),'transition')
            checks.update(cases=1,arcs=d.m,nodes=d.n)
        print(family,dict(checks),round(time.process_time()-tic,3),flush=True)
    print('PASS')


if __name__=='__main__':test()
