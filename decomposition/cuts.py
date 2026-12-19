"""Learn Boolean decomposition costs from exact small-support dynamic programs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, time, resource, random, sys, hashlib
from pathlib import Path
from functools import lru_cache
from collections import Counter
from math import log2

class Truth:
    def __init__(self,n):
        self.n=n
        self.N=1<<n
        self.M=(1<<self.N)-1
        self.x=[sum(1<<j for j in range(self.N) if j & (1<<i)) for i in range(n)]
        self.term={0:0, **{x:i+1 for i,x in enumerate(self.x)}}
    def canon(self,f):
        return f^self.M if f&1 else f
    def cofs(self,f):
        for i,x in enumerate(self.x):
            b=1<<i
            d=(f^(f>>b))&(self.M^x)
            if d:
                d|=d<<b
                l=f^(d&x)
                yield i,l,l^d,d
    def actions(self,f):
        # (local AIG cost, cofactor, cofactor, variable, operation)
        for i,l,h,d in self.cofs(f):
            if l==0: yield (1,h,0,i,'and')
            elif h==0: yield (1,l,0,i,'nand_sel')
            elif l==self.M: yield (1,h,0,i,'or_not_sel')
            elif h==self.M: yield (1,l,0,i,'or')
            elif d==self.M: yield (3,l,0,i,'xor')
            else:
                yield (3,l,h,i,'mux')
                yield (4,l,d,i,'dav')
                yield (4,h,d,i,'ndav')
    def features(self,f):
        cs=list(self.cofs(f))
        n=len(cs)
        def density(y):
            k=y.bit_count()
            return min(k,self.N-k)*2/self.N
        inf=[d.bit_count()/self.N for _,l,h,d in cs]
        flip=[min(x,1-x) for x in inf]
        canal=[min(density(l),density(h)) for _,l,h,d in cs]
        delta=[abs(density(l)-density(h)) for _,l,h,d in cs]
        derivative=[density(d) for _,l,h,d in cs]
        boundary=[int(not c or not z) for c,z in zip(canal,derivative)]
        out=[n,n*n,density(f),sum(boundary),n-sum(boundary)]
        for v in inf,flip,canal,delta:
            out.extend([min(v),max(v),sum(v)/n,sum(x*x for x in v)/n,sum(v)])
        return out
    def sample(self,r):
        p=[z if r.getrandbits(1) else self.M^z for z in self.x]
        pool=p[:]
        r.shuffle(p)
        while len(p)>1:
            a=p.pop(); b=p.pop()
            y=r.choice((a&b,a|b,a^b,(a&b)|((self.M^a)&r.choice(pool))))
            pool.append(y); p.insert(r.randrange(len(p)+1),y)
        y=p[0]
        for _ in range(r.randrange(2,18)):
            a,b=r.sample(pool,2)
            y=r.choice([y&a,y|a,y^a,(y&a)|(b&~a),(a^b)&y, (a&b)|y])
            pool.append(y)
        return self.canon(y)
    def label(self,f):
        memo={y:0 for y in self.term}
        def dp(y):
            y=self.canon(y)
            if y not in memo:
                memo[y]=min(c+dp(a)+dp(b) for c,a,b,_,_ in self.actions(y))
            return memo[y]
        value=dp(f)
        return value, memo
    def invariant(self,f):
        # Sorted absolute Walsh spectrum. Collisions overexclude training roots.
        w=[1-2*((f>>i)&1) for i in range(self.N)]
        span=1
        while span<self.N:
            for start in range(0,self.N,span*2):
                for j in range(start,start+span):
                    w[j],w[j+span]=w[j]+w[j+span],w[j]-w[j+span]
            span*=2
        return tuple(sorted(abs(x) for x in w))
    def make(self,fn):
        return sum((int(fn(i))&1)<<i for i in range(self.N))

def held(n):
    t=Truth(n)
    k=n//2; m=(1<<k)-1
    def add(i):return (i&m)+((i>>k)&m)+(i>>(2*k))
    def sub(i):return (i&m)-((i>>k)&m)-(i>>(2*k))
    def prod(i):return (i&m)*((i>>k)&m)+(i>>(2*k))
    fs={}
    for j in range(k+1):
        fs[f'add_{j}']=t.make(lambda i:add(i)>>j)
        fs[f'sub_{j}']=t.make(lambda i:sub(i)>>j)
    for j in range(k,2*k):fs[f'mul_{j}']=t.make(lambda i:prod(i)>>j)
    for j in range(1,n):fs[f'vote_{j}']=t.make(lambda i:i.bit_count()>=j)
    for j in range(1,n.bit_length()):fs[f'count_{j}']=t.make(lambda i:i.bit_count()>>j)
    for j in range(k):
        fs[f'max_{j}']=t.make(lambda i:max(i&m,(i>>k)&m)>>j)
        fs[f'min_{j}']=t.make(lambda i:min(i&m,(i>>k)&m)>>j)
    for j in range(n.bit_length()):
        fs[f'priority_{j}']=t.make(lambda i:i.bit_length()>>j)
    if n>=6:
        for j in range(n-2):
            fs[f'rotate_{j}']=t.make(lambda i:i>>((j+(i>>(n-2)))%(n-2)))
    # Keep one root per absolute spectrum at each width.
    out={}
    for name,x in fs.items():
        if len(list(t.cofs(x)))==n:out.setdefault(t.invariant(x),(name,x))
    return list(out.values())

def generate(N=1200):
    t=Truth(6); rng=random.Random(943)
    blocked={t.invariant(x) for name,x in held(6)}
    obs={}; roots=set(); st=time.monotonic()
    while len(roots)<N:
        y=t.sample(rng)
        if y in roots or len(list(t.cofs(y)))!=6 or t.invariant(y) in blocked:continue
        roots.add(y)
        val,memo=t.label(y)
        for x in [y]+rng.sample(list(memo),min(len(memo),28)):
            if memo[x] and x not in obs:
                obs[x]=[memo[x],*t.features(x)]
        if len(roots)%200==0:
            print(len(roots),len(obs),round(time.monotonic()-st,1),flush=True)
            np.savez('dataset.npz',x=np.array(list(obs.values())),tt=np.array(list(obs),np.uint64),roots=np.array(sorted(roots),np.uint64))
    print('label cpu',time.process_time(),flush=True)
if __name__=='__main__':generate(int(sys.argv[1]))
