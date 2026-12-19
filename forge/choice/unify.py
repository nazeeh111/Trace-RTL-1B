"""Learned search can exchange internal logic only through proved interfaces.

The e-classes here are signed. A union is allowed for complementary functions
too. Simulation proposes a partner. A SAT budget limits work, never proof.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import sys,random,time,hashlib
from pysat.solvers import Solver

ROOT=Path(__file__).resolve().parents[1]
for d in ('agent','recover','engine','credit'):
    sys.path.append(str(ROOT/d))
from graph import Graph
from ledger import var

def phase(a):return a&1
def node(a):return a>>1

class Arena:
    def __init__(self,n,seed=3,limit=65000):
        self.n=n
        self.limit=limit
        self.stats=Counter()
        self.solver=Solver(name='g4')
        self.solver.add_clause([-1])
        self.random=random.Random(seed)
        self.width=384
        self.mask=(1<<self.width)-1
        # all-zero, all-one, individual toggles, contiguous carries, random
        x=[0]*n
        for i in range(n):
            x[i]=(self.random.getrandbits(254)<<130)|2
            for k in range(64):
                if i%64==k:x[i]|=1<<(2+k)
                if i%64<=k:x[i]|=1<<(66+k)
        self.sim=[0]+x
        self.buckets=defaultdict(list)
        for k in range(n+1):self.remember(k*2)
        self.gates=[None]*(n+1)
        self.level=[0]*(n+1)
        self.hash={}
        self.alias={}
        self.candidates=defaultdict(dict)
        self.tops=[]
        self.out=None
        self.models=[]
        self.trial=0
        self.witnesses=[]
        self.shortcut={}

    def close(self):self.solver.delete()
    def remember(self,v):
        self.buckets[self.sig(v)].append(v)
        self.buckets[self.sig(v^1)].append(v^1)
    def sig(self,v):
        return self.sim[v>>1]^(self.mask if v&1 else 0)
    def sat(self,values,budget):
        if self.stats['sat']>=self.limit:return None
        self.solver.conf_budget(budget)
        self.stats['sat']+=1
        result=self.solver.solve_limited(assumptions=[var(v) for v in values])
        if result is None:self.stats['unknown']+=1
        return result
    def equal(self,x,y,budget=300):
        if x==y:return True
        if self.sig(x)!=self.sig(y):return False
        for a,b in [(x,y^1),(x^1,y)]:
            result=self.sat([a,b],budget)
            if result is None:return False
            if result:
                if len(self.witnesses)<128:
                    self.stats['witness']+=1
                    bits=sum(1<<(i-2) for i in self.solver.get_model() if 2<=i<=self.n+1)
                    self.witnesses.append(bits)
                return False
        return True

    def enrich(self):
        if not self.witnesses:return
        vals=[0]*(self.n+1)
        samples=sorted(set(self.witnesses))
        self.witnesses.clear()
        other=(1<<len(samples))-1
        for j,row in enumerate(samples):
            while row:
                v=row&-row;row-=v
                vals[v.bit_length()]|=1<<j
        def sig(x):return vals[x>>1]^(other if x&1 else 0)
        for a,b in self.gates[self.n+1:]:
            vals.append(sig(a)&sig(b))
        self.buckets.clear()
        self.mask|=other<<self.width
        for k,u in enumerate(vals):
            self.sim[k]|=u<<self.width
            if k not in self.alias:self.remember(k*2)
        self.width+=len(samples)

    def make(self,a,b):
        # This primitive is called only with canonical, already proved inputs.
        if a>b:a,b=b,a
        if a==0 or a^b==1:return 0
        if a==1 or a==b:return b
        key=a,b
        if key in self.hash:return self.hash[key]
        k=len(self.gates)
        if k>=80000:raise ValueError('choice graph limit')
        self.gates.append(key)
        self.level.append(1+max(self.level[a>>1],self.level[b>>1]))
        self.sim.append(self.sig(a)&self.sig(b))
        x,y=var(a),var(b);z=k+1
        self.solver.add_clause([-z,x])
        self.solver.add_clause([-z,y])
        self.solver.add_clause([-x,-y,z])
        new=k*2
        members=self.buckets[self.sig(new)]
        ref=next((q for q in members[:4] if self.equal(new,q)),None)
        if ref is not None:
            self.stats['merged']+=1
            self.alias[k]=ref
            # Feed proved consequences to the incremental solver.
            self.solver.add_clause([-z,var(ref)])
            self.solver.add_clause([z,-var(ref)])
            new=ref
        else:self.remember(new)
        self.hash[key]=new
        return new

    def record(self,target,a,b,source,label,charge,typed):
        j=target>>1
        if j<=self.n or j in (a>>1,b>>1) or a>>1==b>>1 or min(a,b)<2:return
        key=(min(a,b),max(a,b),target&1)
        old=self.candidates[j].get(key)
        if old is None:
            self.candidates[j][key]=[float(charge),float(typed),1,{source},label]
        else:
            old[0]+=float(charge)
            old[1]+=float(typed)
            old[2]+=1
            old[3].add(source)

    def insert(self,graph,name,prices=None):
        if graph.n!=self.n:raise ValueError('input arity')
        if prices is not None and len(prices)!=len(graph.gates):raise ValueError('prices')
        table=[2*k for k in range(self.n+1)]
        def lit(x):return table[x>>1]^(x&1)
        weights=typed_prices(graph)
        for j,(x,y) in enumerate(graph.gates[self.n+1:],self.n+1):
            a,b=lit(x),lit(y)
            v=self.make(a,b)
            table.append(v)
            self.record(v,a,b,name,j,weights[j] if prices is None else prices[j],weights[j])
            if len(self.witnesses)>=64:self.enrich()
        self.enrich()
        out=list(map(lit,graph.out))
        if self.out is None:self.out=out
        if len(self.out)!=len(out):raise ValueError('output arity')
        # Distinct unproven outputs cannot be exchanged. Even in that case
        # each previously merged internal boundary has its own SAT proof.
        valid=0
        for x,y in zip(self.out,out):
            if x==y:valid+=1;continue
            if self.equal(x,y,1700):
                valid+=1
                for (u,v,p),r in list(self.candidates[y>>1].items()):
                    self.record(x^(y&1)^p,u,v,name,r[4],r[0]/r[2],r[1]/r[2])
        self.stats['aligned_outputs']+=valid
        self.stats['excluded_outputs']+=len(out)-valid
        self.tops.append((name,valid,len(out)))
        self.models.append(table)
        return valid

    def report(self):
        n=sum(len(v) for v in self.candidates.values())
        return dict(self.stats,nodes=len(self.gates)-self.n-1,classes=len(self.candidates),options=n,
                    flexible=sum(len(v)>1 for v in self.candidates.values()),sources=self.tops)

def typed_prices(g):
    refs=Counter(x>>1 for x in g.out)
    for a,b in g.gates[g.n+1:]:refs[a>>1]+=1;refs[b>>1]+=1
    prices=[0.]*(g.n+1)+[.715]*(len(g.gates)-g.n-1)
    # Technology-independent control. A mux/XOR has three AND nodes but can
    # bind as one cell. Do not discount separately required internal terms.
    for i,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        if not a&b&1 or min(a,b)>>1<=g.n:continue
        left=g.gates[a>>1];right=g.gates[b>>1]
        hits=sum(int((u^v)==1) for u in left for v in right)
        if not hits:continue
        for x in [a,b]:
            if refs[x>>1]==1:prices[x>>1]=.22
        prices[i]=1.15 if hits==2 else 1.36
    return prices
