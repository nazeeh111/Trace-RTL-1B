"""Bounded exact joint synthesis with optional neural search hints.

The phase preferences only initialize a SAT search. They add no clauses.
All nonconstant two-input Boolean functions can be expressed by an AND
with signed inputs or an XOR, up to output complementation. Unused slots
are legal, so a negative answer at k rules out every shorter program too.
"""
from specification import Solution,axes,parts,step
from pysat.solvers import Solver
from itertools import combinations
from collections import Counter
import random

def necessary(p):
    """Detect input pairs whose required sets of output codes are disjoint."""
    n=len(p.inputs)
    if n>8 or (p.mask,p.inputs)!=axes(n):return []
    forced=[]
    for i,x in enumerate(p.inputs):
        both=0
        for a in p.allowed:both|=a&(a>>(1<<i))
        if (p.mask^x)&~both:forced.append(i)
    return forced

def bit_indices(x):
    while x:
        q=x&-x
        yield q.bit_length()-1
        x^=q

def refutations(p,plan):
    a,b=plan.run(p)
    good=0
    for t,y in zip(parts(a,b,p.mask),p.allowed,strict=True):good|=t&y
    return p.mask^good

class Machine:
    def __init__(self,p,k,solver):
        n=len(p.inputs)
        if not (2<=n<=8 and 0<=k<=10 and p.mask.bit_length()<=256):
            raise ValueError('exact synthesis bounds')
        self.p=p
        self.solver=solver
        self.add=solver.add_clause
        self.total=1
        self.add([1])
        self.rows=0
        self.gates=[]
        self.roots=[]
        for i in range(n,n+k):
            # Fanins are distinct and ordered. A duplicate input can
            # only compute a literal or constant, both free at the ports.
            a=self.select(i-1)
            b=self.select(i-1)
            for u in range(i-1):
                for v in range(u):self.add([-a[u],-b[v]])
            neg_l,neg_r,xor=[self.var() for _ in range(3)]
            self.add([-xor,-neg_l]);self.add([-xor,-neg_r])
            self.gates.append((a,b,neg_l,neg_r,xor))
        for _ in range(2):self.roots.append((self.select(1+n+k),self.var()))
        self.forced=necessary(p)
        for i in self.forced:
            users=[choices[i+1] for choices,neg in self.roots]
            for a,b,*_ in self.gates:
                if i<len(a):users.append(a[i])
                if i>0:users.append(b[i-1])
            self.add(users)

    def var(self):
        self.total+=1
        return self.total
    def select(self,n):
        options=[self.var() for _ in range(n)]
        self.add(options)
        for a,b in combinations(options,2):self.add([-a,-b])
        return options

    def mux(self,options,wires):
        z=self.var()
        for use,w in zip(options,wires,strict=True):
            if abs(w)==1:self.add([-use,z if w>0 else -z])
            else:
                self.add([-use,w,-z])
                self.add([-use,-w,z])
        return z

    def parity(self,u,v,z=None,guard=None):
        if z is None:z=self.var()
        prefix=[] if guard is None else [-guard]
        for row in [[u,v,-z],[-u,-v,-z],[u,-v,z],[-u,v,z]]:self.add(prefix+row)
        return z

    def observe(self,j):
        bit=1<<j
        if not self.p.mask&bit or self.rows&bit:raise ValueError('invalid counterexample row')
        self.rows|=bit
        live=[1 if bit&x else -1 for x in self.p.inputs]
        for a,b,m,n,flag in self.gates:
            x=self.parity(self.mux(a,live[:-1]),m)
            y=self.parity(self.mux(b,live[1:]),n)
            z=self.var()
            self.add([flag,-x,-y,z]);self.add([flag,x,-z]);self.add([flag,y,-z])
            self.parity(x,y,z,flag)
            live.append(z)
        first,second=[self.parity(self.mux(sel,[-1]+live),phase) for sel,phase in self.roots]
        for v,rows in enumerate(self.p.allowed):
            if not bit&rows:self.add([-first if v&1 else first,-second if v&2 else second])

    def prefer(self,hint):
        signs=[]
        for (a,b,m,n,xor),(x,y,k) in zip(self.gates,hint.gates):
            signs.extend([a[x],b[y-1],m if k&1 else -m,n if k&2 else -n,xor if k==4 else -xor])
            signs.extend(-v for i,v in enumerate(a) if x!=i)
            signs.extend(-v for i,v in enumerate(b) if y!=i+1)
        for (sel,inv),root in zip(self.roots,hint.roots,strict=True):
            j=1+(root>>1)
            if 0<=j<len(sel):
                signs.extend(v if i==j else -v for i,v in enumerate(sel))
                signs.append(inv if root&1 else -inv)
        if signs:self.solver.set_phases(signs)

    def program(self):
        values={v for v in self.solver.get_model() if v>0}
        def one(sel):
            (index,)=[i for i,v in enumerate(sel) if v in values]
            return index
        gates=tuple((one(a),one(b)+1,4 if f in values else int(m in values)+2*int(n in values))
                    for a,b,m,n,f in self.gates)
        roots=tuple(2*(one(x)-1)+int(f in values) for x,f in self.roots)
        return Solution(gates,roots).prune(len(self.p.inputs))

def bounded(p,k,*,hint=None,policy='cold',seed=719,conflicts=1200,initial=12,batch=6,max_rounds=32):
    if min(conflicts,initial,batch,max_rounds)<1:raise ValueError('budget')
    if policy not in ('cold','phase','witness','both'):raise ValueError('mode')
    if policy!='cold' and hint is None:raise ValueError('a prior is required')
    if not (2<=len(p.inputs)<=8 and 0<=k<=10 and p.mask.bit_length()<=256):
        raise ValueError('bounds')
    if len(necessary(p))>k+2:return None,dict(status='unsat',bound=k,lower=True,conflicts=0,rows=0,calls=0)
    informative=p.mask
    for mask in p.allowed:informative&=mask
    order=list(bit_indices(p.mask^informative))
    random.Random(seed).shuffle(order)
    if policy in ('witness','both'):
        bad=refutations(p,hint)
        order.sort(key=lambda i:0 if bad&(1<<i) else 1)
    with Solver(name='m22') as solver:
        circuit=Machine(p,k,solver)
        for j in order[:initial]:circuit.observe(j)
        if policy in ('phase','both'):circuit.prefer(hint)
        outcome='unknown';result=None;calls=0;first=None
        for t in range(max_rounds):
            remaining=conflicts-solver.accum_stats()['conflicts']
            if remaining<=0:break
            solver.conf_budget(remaining)
            calls+=1
            sat=solver.solve_limited()
            if sat is None:break
            if not sat:
                outcome='unsat';break
            proposal=circuit.program()
            wrong=refutations(p,proposal)
            if first is None:first=wrong.bit_count()
            if wrong&circuit.rows:raise ArithmeticError('SAT violated observed row')
            if not wrong:
                result=proposal.verify(p);outcome='sat'
                if len(result.gates)>k:raise ArithmeticError('gate bound violated')
                break
            if t+1<max_rounds:
                add=[j for j in order if wrong&(1<<j)][:batch]
                if not add:raise ArithmeticError('missing refutation')
                for j in add:circuit.observe(j)
        stats=solver.accum_stats()
        return result,dict(status=outcome,bound=k,calls=calls,rows=circuit.rows.bit_count(),
                     first_errors=first,conflicts=stats['conflicts'],decisions=stats['decisions'],
                     propagations=stats['propagations'],variables=circuit.total)
