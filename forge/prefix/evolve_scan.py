"""Propose carry DAGs by mutating and crossing ordered interval schedules.

Each step pays for an entire population of distinct graph evaluations.
No synthesis, SAT or timing query is made inside the optimization loop.
An equal-sized search can replace the critic by a structural heuristic.
"""
from scan import ROOT,Path,Graph,schedule,realize,mutate,TREES,RAILS,digest,sys,random
from scan_model import describe,Policy,np

def structural(graphs,key):
    if key=='cover':
        sys.path.append(str(ROOT/'phase'))
        from virtual import Analytic
        mapper=Analytic()
        area=[mapper(g)[0] for g in graphs]
    elif key=='size':
        area=[g.score()[0]*.67 for g in graphs]
    else:raise ValueError('structural reference')
    # A fixed two-input gate estimate with an allowance for IO and load.
    return np.asarray([(a,.28+.022*g.score()[1]) for a,g in zip(area,graphs,strict=True)])

def parents(n):
    for tree in ('ripple','brent','kogge','sklansky','han','block2','block3','block4'):
        for r in range(RAILS):
            yield schedule(n,tree,r)

def sample(n,seed,elites):
    rng=random.Random(seed)
    if not elites:yield from parents(n)
    while True:
        if not elites or rng.random()<.13:
            plan=schedule(n,rng.choice(TREES),rng.randrange(RAILS))
        else:
            z=rng.random()
            plan=elites[int((z*z)*len(elites))]
            if rng.random()<.45:
                other=rng.choice(elites)
                i,j=sorted(rng.sample(range(n+1),2))
                plan=plan[:i]+other[i:j]+plan[j:]
        yield mutate(plan,rng)

def plan_id(plan):
    return digest(repr(tuple(map(tuple,plan))).encode())

def explore(make,n,model,*,seed=938,amount=32,rounds=3,limit=1.72,guide=True):
    if not 4<=n<=128 or not 1<=amount<=128 or not 1<=rounds<=8 or not .3<=limit<=2.5:
        raise ValueError('search budget')
    seen=set()
    plans=set()
    order=[]
    sequence=[]
    for step in range(rounds):
        parents=[row[-1] for row in order[:max(4,amount//4)]] if guide else []
        pool=[];graphs=[];ids=[]
        for k,plan in enumerate(sample(n,seed+1741*step,parents)):
            if k>40*amount:break
            if plan in plans:continue
            plans.add(plan)
            g=make(plan)
            key=digest(g.binary())
            if key in seen:continue
            seen.add(key)
            pool.append(plan);graphs.append(g);ids.append(key)
            if len(pool)==amount:break
        if not pool:break
        if isinstance(model,str):
            predictions=structural(graphs,model)
        else:
            predictions=model.batch([describe(g,plan) for g,plan in zip(graphs,pool,strict=True)])
        for (a,d),plan,key in zip(predictions,pool,ids,strict=True):
            a=float(a);d=float(d)
            score=a*(1.+2.5*max(0.,d-limit))
            order.append((score,d,a,key,step,plan))
        order.sort()
        score,d,a,key,j,plan=order[0]
        sequence.append(dict(step=step,selected=j,forecast=[a,d],score=score,graph=key,
                             evaluated=len(seen),plan=plan))
    if not sequence:raise ValueError('empty search')
    return sequence

def site(n,flags):
    """A canonical local context derived only from the operand interface.

    Never copy the values of private inputs. Compress repeated literals
    so the local computation can see constants, inversions and aliasing.
    """
    index={}
    def rename(k):
        if k<2:return k
        z=index.setdefault(k>>1,len(index)+1)
        return (z<<1)^(k&1)
    a,b,cin,sub=flags
    x=list(map(rename,a));y=list(map(rename,b));c=rename(cin)
    inv=rename(sub) if sub is not None else None
    def build(plan):
        g=Graph(len(index))
        z,co=realize(g,x,y,c,plan,inv)
        g.out=z+[co]
        return g.prune()
    return (n,tuple(x),tuple(y),c,inv),build

class Planner:
    def __init__(self,model,*,seed=938,amount=32,rounds=3,limit=1.66,guide=True,sites=8):
        self.model=model
        self.options=dict(seed=seed,amount=amount,rounds=rounds,limit=limit,guide=guide)
        self.cache={};self.calls=0;self.sites=sites
    def choose(self,a,b,cin,sub=None):
        n=len(a)
        if not 6<=n<=96 or n!=len(b) or (sum(x>1 for x in a)+sum(y>1 for y in b))<n//2:
            return None
        signature,build=site(n,(a,b,cin,sub))
        if signature not in self.cache:
            if len(self.cache)>=self.sites:return None
            self.cache[signature]=explore(build,n,self.model,**self.options)
        self.calls+=1
        return self.cache[signature][-1]['plan']
    def stats(self):
        return dict(distinct=len(self.cache),calls=self.calls,
                    trials=sum(x[-1]['evaluated'] for x in self.cache.values()),
                    searches=list(self.cache.values()),**self.options)

def compiler(base,planner):
    """Bind to both guarded and ordinary passes of the CPU compiler."""
    class Prefix(base):
        def add(self,a,b,cin=0):
            plan=planner.choose(a,b,cin)
            if plan is None:return super().add(a,b,cin)
            z,c=realize(self.g,a,b,cin,plan)
            if hasattr(self,'save'):self.save(a,b,z)
            return z,c
        def dual(self,a,b,sub,cin=None):
            carry=0 if cin is None else self.g.XOR(cin,sub)
            plan=planner.choose(a,b,carry,sub)
            if plan is None:return super().dual(a,b,sub,cin)
            z,_=realize(self.g,a,b,carry,plan,sub)
            if hasattr(self,'save'):self.save(a,b,z)
            return z
    return Prefix
