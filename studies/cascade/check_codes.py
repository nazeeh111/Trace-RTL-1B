from partition import Universe,Graph,require,Counter
from codes import recipes,encode,combine,bits
import random,time


def test():
    count=Counter()
    tick=time.process_time()
    for n in (2,3,4):
        for trial in range(min(1<<(n*n),1100)):
            value=trial if n<=3 else random.Random(trial).randrange(65536)
            rows=tuple((value>>(n*i))&((1<<n)-1) for i in range(n))
            if len(set(rows))<=1:continue
            for phase,op,v,source in recipes(rows,n):
                count[source]+=1
                out=combine(n,n,op,v)
                require(out^(phase*((1<<(n*n))-1))==value,'unfaithful representation')
    rng=random.Random(459)
    for n in range(2,11):
        for trial in range(12):
            order=list(range(1,n+1))
            rng.shuffle(order)
            u=Universe(order)
            g=Graph(n)
            lines=list(range(2,2*n+2,2))
            def lit():return rng.choice(lines)^rng.randrange(2)
            for i in range(32):lines.append(rng.choice((g.AND,g.OR,g.XOR))(lit(),lit()))
            g.out=rng.sample(lines,8)
            answers=u.load(g)
            for f in answers:
                d=u.dep[f>>1]
                for pos in list(bits(d))[1:]:
                    try:grid=u.cut(f,pos)
                    except ValueError as e:
                        if 'width' not in str(e):raise
                        continue
                    u.confirm(f,grid,pos)
                    count['grids']+=1
            for word in range(1<<n):
                def pin(x):return (word>>(x-1))&1
                data=[0]+[pin(i+1) for i in range(n)]
                def use(x):return data[x>>1]^(x&1)
                for a,b in g.gates[n+1:]:data.append(use(a)&use(b))
                def state(x):
                    while x>1:
                        v,a,b=u.split(x)
                        x=b if pin(order[v]) else a
                    return x
                require(list(map(state,answers))==list(map(use,g.out)),'BDD differential')
                count['patterns']+=1
    print('PASS',dict(count),round(time.process_time()-tick,3))


if __name__=='__main__':test()
