"""Independent truth, local decoder, and global program tests."""
from coordinates import (itertools,random,Counter,Graph,extract,Stage,Chain,require,base,
                         coding,belongs,construct,optimum,prices,STANDARD,np,possibilities)
from fabric import circuit


def simulate(g,value):
    a=[0]+[value>>i&1 for i in range(g.n)]
    def get(z):return a[z>>1]^(z&1)
    for x,y in g.gates[g.n+1:]:a.append(get(x)&get(y))
    return sum(get(z)<<i for i,z in enumerate(g.out))


def rejects(f):
    try:f()
    except ValueError:return
    raise AssertionError('failed rejection')


def check():
    rng=random.Random(2)
    count=Counter()
    for m in range(1,13):
        for scheme in STANDARD:require(belongs(m,coding(m,scheme)),'classical code')
        require(len(possibilities(m))==2**(m-1)-1,'complement orbits')
    for family in ('channel','sticky','packet','token','duel','threshold','tag','refresh'):
        for seed in range(10):
            g,order,bounds=circuit(family,seed)
            if not g.out:continue
            chunks=list(zip([0]+list(bounds),list(bounds)+[len(order)]))
            blocks=[order[a:b] for a,b in chunks]
            chain=extract(g,blocks)
            require(chain.order==tuple(order),'input permutation changed')
            i=rng.randrange(len(blocks)-1)
            t=chain.stages[i].compose(chain.stages[i+1])
            merged=Chain(chain.pins,chain.outputs,chain.stages[:i]+(t,)+chain.stages[i+2:])
            merged.validate()
            for v in range(min(32,1<<g.n)):
                q=rng.randrange(1<<g.n)
                require(simulate(g,q)==chain.simulate(q)==merged.simulate(q),'simulation')
                count['traces']+=1
            choices=[base(m) for m in chain.sizes]
            matrices=[prices(s,choices[j],choices[j+1]) for j,s in enumerate(chain.stages)]
            plan,optimal,regret=optimum(chain,choices,matrices=matrices)
            graph,r=construct(chain,plan,g)
            require(r['units']==optimal,'whole cost')
            count.update(parents=1,audited=1,coordinates=r['coordinates'],tests=sum(len(v) for v in regret))
            if t.rows<=64:
                graph,_=construct(merged,[coding(m,'binary') for m in merged.sizes],g)
                count['audited']+=1
            if g.n<=8:
                for v in range(1<<g.n):require(simulate(g,v)==simulate(graph,v),'exhaustive')
            if np.prod(list(map(len,choices)))<=2000:
                total=len(choices)
                routes=list(itertools.product(*[range(len(x)) for x in choices]))
                def score(q):return sum(matrix[0][q[i],q[i+1]] for i,matrix in enumerate(matrices))
                costs=list(map(score,routes))
                require(min(costs)==optimal,'program optimum')
                for j,values in enumerate(regret):
                    for k,v in enumerate(values):
                        check=min(s for s,z in zip(costs,routes) if z[j]==k)
                        require(abs(v+optimal-check)<1e-6,'counterfactual optimum')
                        count['exact']+=1
    rejects(lambda:prices(Stage((1,),3,1,(0,)*6,(0,),(37,)),((2,),),((),)))
    print('PASS',dict(count))


if __name__=='__main__':check()
