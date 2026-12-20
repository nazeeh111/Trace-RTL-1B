"""Learned separators for mutually exclusive datapath operations."""
from pathlib import Path
from collections import Counter
from time import process_time
from pysat.solvers import Solver
import random,sys

ROOT=Path(__file__).resolve().parents[1]
for name in ['agent','recover']:
    sys.path.append(str(ROOT/name))
from graph import Graph
from build import Task,decode as direct_decode,key

def decode(tasks,model,beam=4,seed=19):
    if hasattr(model,'separate'):
        return model.separate(tasks,beam,seed)
    return direct_decode(tasks,model,beam=beam,seed=seed)

def sat(v):
    j=(v>>1)+1
    return -j if v&1 else j

class Predicates(Graph):
    """All guards and all substitute signals refer to the unmodified original graph.

    In particular, a separator does not assume a one-hot encoding of any input.
    Selections for which neither disjointness nor a separator can be demonstrated
    are left to the original implementation.
    """
    def __init__(self,n,model=None,beam=5,seed=21,max_queries=4096):
        super().__init__(n)
        self.net=model;self.beam=beam;self.seed=seed
        self.limit=max_queries
        self.solver=Solver(name='g4')
        self.solver.add_clause([-1])
        self.bound=n+1;self.written=n+1
        self.signals=[]
        self.multi=Counter()
        self.hist=Counter()
        self.examples=[]
        self.enabled=True
        self.reach={}
        self.aux={}
        self.active=False

    def close(self):
        self.solver.delete()

    def witness(self,*values):
        if self.hist['sat']>=self.limit:return None
        while self.written<len(self.gates):
            i=self.written;self.written+=1
            a,b=map(sat,self.gates[i]);v=i+1
            self.solver.add_clause([a,-v])
            self.solver.add_clause([b,-v])
            self.solver.add_clause([-a,-b,v])
        self.hist['sat']+=1
        self.solver.conf_budget(500)
        result=self.solver.solve_limited(assumptions=list(map(sat,values)))
        if result is None:
            self.hist['unknown']+=1
            return None
        if not result:return False
        assignment=set(x for x in self.solver.get_model() if x>0)
        return sum(1<<i for i in range(self.n) if i+2 in assignment)

    def record(self,bits):
        self.examples.append(bits)
        bit=1<<self.samples
        self.samples+=1
        self.mask|=bit
        for i in range(1,self.n+1):
            if bits>>(i-1)&1:self.signals[i]|=bit
        for i in range(self.n+1,len(self.signals)):
            a,b=self.gates[i]
            self.signals[i]|=self.signal(a)&self.signal(b)&bit

    def signal(self,v):
        if v>>1>=len(self.signals):
            while len(self.signals)<=v>>1:
                a,b=self.gates[len(self.signals)]
                self.signals.append(self.signal(a)&self.signal(b))
        return self.signals[v>>1]^(self.mask if v&1 else 0)

    def freeze(self,outputs,candidates=()):
        self.bound=len(self.gates)
        self.samples=256
        self.mask=(1<<self.samples)-1
        rng=random.Random(self.seed)
        self.signals=[0]+[1|(rng.getrandbits(self.samples-2)<<2) for _ in range(self.n)]
        self.multi.update(v>>1 for v in outputs)
        for i,(a,b) in enumerate(self.gates[self.n+1:],self.n+1):
            self.multi[a>>1]+=1;self.multi[b>>1]+=1
        self.lib=sorted({v>>1 for v in candidates if v>>1>self.n})
        self.active=True

    def dependencies(self,v):
        i=v>>1
        if i<=self.n:return (1<<(i-1)) if i else 0
        if i not in self.reach:
            a,b=self.gates[i]
            self.reach[i]=self.dependencies(a)|self.dependencies(b)
        return self.reach[i]

    def disjoint(self,vals):
        if len(vals)<2 or super().disjoint(vals):return True
        if not self.enabled or len(vals)>64:return False
        # For small supports the parent's direct truth-table test is exact.
        if self.tables(vals) is not None:return False
        accum=0
        for x in vals:
            if accum and self.witness(accum,x) is not False:return False
            accum=self.OR(accum,x)
        self.hist['wide_disjoint']+=1
        return True

    def cone(self,v,limit=160):
        if v in self.aux:return self.aux[v]
        todo=[v>>1];visited=set()
        while todo and len(visited)<limit:
            k=todo.pop()
            if k>self.n and k not in visited:
                visited.add(k)
                todo.extend(x>>1 for x in self.gates[k])
        return visited

    def divides(self,low,high,default,choices):
        # A permissive cost proxy counts an existing shared signal once.
        d=self.cone(default)
        def cost(v):
            j=v>>1
            if j<=self.n:return (0,0)
            return (sum(k>=self.bound or self.multi[k]<2 or k in d for k in self.cone(v)),self.level[j])
        best=default;bestkey=cost(best)
        for value in choices:
            k=cost(value)
            if k<bestkey:
                best,bestkey=value,k
        return best

    def solve(self,low,high,inputs,vals,a,b):
        if a&b or len(inputs)<2:return None
        aliases=set()
        leaves=[];columns=[]
        m=a|b
        for i,v in zip(inputs,vals):
            z=key(v&m,m)
            if z and z not in aliases:
                aliases.add(z);leaves.append(i);columns.append(v)
        if len(leaves)<2:return None
        task=Task(tuple(columns),b,m,6)
        if not m:return None
        t0=process_time()
        sol,n=decode([task],self.net,beam=self.beam,seed=self.seed)
        self.hist['policy_ms']+=round((process_time()-t0)*1000)
        self.hist['states']+=n
        self.hist['requests']+=1
        if sol[0] is None:return None
        program,j,inv=sol[0]
        for x,y,op in program:
            u,v=leaves[x],leaves[y]
            w=self.XOR(u,v) if op==4 else self.AND(u^(op&1),v^((op>>1)&1))
            leaves.append(w)
        return (leaves[j] if j>=0 else 0)^inv

    def separator(self,low,high,default):
        classic=super().separator(low,high,default)
        if not self.active or not self.enabled:return classic
        self.hist['targets']+=1
        if self.level[classic>>1]<2:return classic
        self.hist['difficult']+=1
        if self.hist['requests']>=128:return classic
        if self.witness(low,high) is not False:return classic
        roots=self.dependencies(low)|self.dependencies(high)
        # Use a full truth table for narrow controls, and a counterexample loop
        # over free primary inputs and pre-existing divisors for wider controls.
        truth=self.tables([low,high])
        base=[2*(k+1) for k in range(self.n) if roots>>k&1]
        cand=[2*i for i in self.lib if i!=default>>1 and not self.dependencies(2*i)&~roots
              and self.multi[i]>=2 and self.level[i]<self.level[classic>>1]]
        if truth is not None:
            mask,_,(a,b)=truth
            value=self.tables([low,high]+base+cand)[2][2:]
            data=dict(zip(base+cand,value))
        else:
            for v in [low,high]:
                if not self.signal(v):
                    ce=self.witness(v)
                    if ce is None:return classic
                    if ce is False:return int(v==low)
                    self.record(ce)
        for step in range(5):
            if truth is None:
                a=self.signal(low);b=self.signal(high)
                data={v:self.signal(v) for v in base+cand}
            m=a|b
            if not m:return classic
            def score(i):
                v=data[i]&m
                return (min((v^b).bit_count(),(v^a).bit_count()),self.level[i>>1],-self.multi[i>>1],i)
            ranked=sorted(data,key=score)
            got=None
            for v in ranked:
                z=data[v]&m
                if z==b or z==a:got=v^int(z==a);break
            if got is None:
                if self.net is None:return classic
                inputs=list(dict.fromkeys(ranked[:8]+base))[:14]
                got=self.solve(low,high,inputs,[data[v] for v in inputs],a,b)
            if got is None or got==classic:return classic
            if truth is None:
                ce=self.witness(low,got)
                if ce is False:ce=self.witness(high,got^1)
                if ce is None:return classic
                if ce is not False:
                    self.record(ce);self.hist['rejected']+=1
                    continue
            self.hist['verified']+=1
            chosen=self.divides(low,high,classic,[got])
            if chosen!=classic:
                self.hist['changed']+=1
                if chosen not in ranked and (chosen^1) not in ranked:self.hist['generated']+=1
            return chosen
        return classic
