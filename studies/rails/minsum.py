"""Structured decoder for local cost models on reconvergent prefixes.

A factor names an encoding for each of the child intervals and the
output. If two consumers read a shared child they must use the same
assignment. Sum-product with separate tree copies would lose that
constraint. Min-sum elimination here retains it, including during local
reoptimization of a large graph with fixed boundary variables.
"""
from lattice import (Path,np,sha,raw,require,Counter,lru_cache,organize,base,
        random,explore,OUTPUT,synthesize,cpu,argparse,code as substrate)
from dataclasses import dataclass
import itertools


def code():return sha(Path(__file__).read_bytes()+substrate().encode())


@dataclass(frozen=True)
class Factor:
    ids:tuple
    values:np.ndarray

    def cost(self,x):
        return float(self.values[tuple(x[i] for i in self.ids)])

    def condition(self,free,x):
        keep=tuple(i for i in self.ids if i in free)
        sliced=self.values[tuple(slice(None) if i in free else x[i] for i in self.ids)]
        return Factor(keep,sliced)


@lru_cache(512)
def tables(w):
    # For each factor and all its assignments, return a flat macro ID.
    ids=[]
    n=w.length
    indices=[]
    offsets=[0]
    for j,(left,right) in enumerate(w.edges):
        nodes=(left,right,n+1+j)
        def movable(t):return n<t<=n+w.latent
        variables=tuple(sorted(t-n-1 for t in nodes if movable(t)))
        vocab={v:k for k,v in enumerate(variables)}
        require(len(vocab)==len(variables),'duplicate child')
        ids.append(variables)
        grid=np.indices((9,)*len(variables),dtype=np.int16)
        value=0
        for t in nodes:
            symbol=grid[vocab[t-n-1]] if movable(t) else (OUTPUT if t==0 or t>n+w.latent else 0)
            value=value*10+symbol
        indices.append(np.asarray(value,np.int16).reshape(-1))
        offsets.append(offsets[-1]+len(indices[-1]))
    return tuple(ids),np.asarray(offsets,np.int32),np.concatenate(indices)


def split(w,x):
    ids,ends,num=tables(w)
    require(len(num)==len(x) and np.isfinite(x).all(),'potential table')
    return [Factor(scope,np.asarray(x[a:b],np.float64).reshape((9,)*len(scope)))
                  for scope,a,b in zip(ids,ends[:-1],ends[1:],strict=True)]


def triple(value):return value//100,value//10%10,value%10


@lru_cache(2)
def measure(style):
    x=np.zeros((1000,2))
    for z in range(1000):
        a,b,c=triple(z)
        if b==9 or (a==9)!=(c==9):continue
        u=synthesize(a,b,c,style)
        x[z]=u.size,u.depth
    return x


def static(w,alpha=0.,style=0):
    ids,ends,num=tables(w)
    metrics=measure(style)[num]
    return split(w,metrics[:,0]+alpha*metrics[:,1])


def total(factors,x):return sum(q.cost(x) for q in factors)


def plan(factors):
    graph={}
    for v in factors:
        for a in v.ids:graph.setdefault(a,set()).update(t for t in v.ids if t!=a)
    order=[]
    width=0
    while graph:
        k=min(graph,key=lambda i:(len(graph[i]),i))
        rest=graph.pop(k)
        width=max(width,len(rest)+1)
        for i in rest:
            graph[i].update(rest)
            graph[i].difference_update((k,i))
        order.append(k)
    return width,order


def exact(factors,x,cap=5):
    width,order=plan(factors)
    if width>cap:return None
    queue=list(factors)
    back=[]
    for i in order:
        active=[q for q in queue if i in q.ids]
        queue=[q for q in queue if i not in q.ids]
        scope=sorted(set().union(*(q.ids for q in active)))
        mat=np.zeros((9,)*len(scope),np.float64)
        for q in active:
            shape=tuple(9 if j in q.ids else 1 for j in scope)
            mat+=q.values.reshape(shape)
        a=scope.index(i)
        rest=tuple(j for j in scope if j!=i)
        back.append((i,rest,np.asarray(np.argmin(mat,axis=a))))
        queue.append(Factor(rest,np.asarray(np.min(mat,axis=a))))
    y=list(x)
    for i,rest,indices in reversed(back):y[i]=int(indices[tuple(y[j] for j in rest)])
    target=sum(float(q.values) for q in queue)
    require(abs(target-total(factors,y))<1.e-6,'elimination trace')
    return tuple(y)


def solve(factors,n,cap=5,sweeps=2):
    require(2<=cap<=6 and sweeps>0,'decoder budget')
    best=min(((k,)*n for k in range(9)),key=lambda y:total(factors,y))
    direct=exact(factors,best,cap)
    if direct is not None:return direct,dict(exact=True,width=plan(factors)[0],blocks=1)
    # On graphs with large separators solve overlapping neighborhoods.
    # Count the initial point, preserve ties and reject any objective rise.
    calls=0
    neighbors=[set([i]) for i in range(n)]
    for q in factors:
        for i in q.ids:neighbors[i].update(q.ids)
    previous=total(factors,best)
    for t in range(sweeps):
        order=range(n) if t%2==0 else reversed(range(n))
        changed=False
        for i in order:
            use=[q for q in factors if not neighbors[i].isdisjoint(q.ids)]
            free=neighbors[i]
            restricted=[q.condition(free,best) for q in use]
            next_=exact(restricted,best,cap)
            if next_ is None:
                restricted=[q.condition({i},best) for q in use]
                next_=exact(restricted,best,cap)
            after=total(factors,next_)
            calls+=1
            require(after<=previous+1.e-6,'nonmonotone local solve')
            if after<previous-1.e-8:
                changed=True
                previous=after
                best=next_
        if not changed:break
    return best,dict(exact=False,width=plan(factors)[0],blocks=calls)


def test(a):
    rng=random.Random(187)
    totals=Counter()
    t=cpu()
    for n in range(3,a.end):
        for net in (base(n,'bk'),base(n,'sk'),base(n,'ks'),explore(n,rng,.65)):
            w=organize(net)
            scopes,starts,index=tables(w)
            values=np.random.default_rng(rng.randrange(1000000)).normal(size=len(index))
            z=split(w,values)
            trial=tuple(rng.randrange(9) for _ in range(w.latent))
            v=static(w)
            require(total(v,trial)==sum(synthesize(*q).size for q in w.tokenization(trial)),'macro indices')
            y,meta=solve(z,w.latent,cap=4,sweeps=1)
            if w.latent<=4:
                brute=min(total(z,u) for u in itertools.product(range(9),repeat=w.latent))
                require(abs(brute-total(z,y))<1.e-6,'exhaustive check')
                totals.update(brute=1)
            totals.update(n=1,exact=int(meta['exact']),blocks=meta['blocks'])
        if n%8==0:print(n,dict(totals),cpu()-t,flush=True)
    print('pass',dict(totals),cpu()-t)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=34)
    test(p.parse_args())
