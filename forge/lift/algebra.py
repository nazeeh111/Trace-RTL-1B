"""Reverse synthesis over sets of legal lane functions.

A demand is a disjunction of cubes (must-be-one, must-be-zero). Each
opcode has its own demand. A program has one datapath instruction sequence
for all opcodes and fresh global control functions per instruction.
Existentially eliminate those controls before search and reconstruct them
only after a complete derivation. No opcode is assumed unreachable.
"""
from dataclasses import dataclass

# An expression is a postfix instruction tree. x is a data divisor, y the
# unresolved word, c,d new scalar predicates shared across all bit lanes.
PORTS='xycd'
X,Y,C,D=0xaaaa,0xcccc,0xf0f0,0xff00

def eval_code(code,x,y,c,d,inv,and_,xor):
    stack=[]
    for token in code:
        if token in PORTS:stack.append((x,y,c,d)[PORTS.index(token)])
        elif token=='~':stack.append(inv(stack.pop()))
        elif token in '&^':
            r=stack.pop()
            stack.append((and_ if token=='&' else xor)(stack.pop(),r))
        else:raise ValueError('invalid opcode')
    if len(stack)!=1:raise ValueError('invalid expression')
    return stack[0]

def word(code,x,y,c,d,m):
    return eval_code(code,x,y,c,d,lambda v:m^v,int.__and__,int.__xor__)

@dataclass(frozen=True,order=True)
class Instruction:
    cost:int
    mask:int
    code:str
    table:tuple
    @property
    def controls(self):
        return 2 if 'd' in self.code else int('c' in self.code)
    @property
    def consumes(self):return 'x' in self.code

def library(gates=3):
    # Enumerate trees, keep the cheapest instance of each 4-input truth
    # function, then collapse identical sets of data/residual cofactors.
    profile={}
    def record(code,z,cost,cnt):
        if z not in profile or (cost,code)<profile[z][:2]:profile[z]=(cost,code,cnt)
    for v,t in zip((X,Y,C,D),PORTS):
        record(t,v,0,0);record(t+'~',v^65535,0,0)
    for i in range(1,gates+1):
        rows=sorted(profile.items())
        for x,(u,a,na) in rows:
            if na>=i:continue
            for y,(v,b,nb) in rows:
                if y>=x:break
                if na+nb+1!=i:continue
                for op,z,w in [('&',x&y,10),('^',x^y,17)]:
                    record(a+b+op,z,u+v+w,i)
                    record(a+b+op+'~',z^65535,u+v+w,i)
    group={}
    for func,(cost,code,cnt) in profile.items():
        if 'y' not in code or not cost or ('d' in code and 'c' not in code):continue
        # Keep at most one occurrence of each variable. Exact sharing of
        # a scalar across arms is covered separately by the MUX primitive.
        if any(code.count(c)>1 for c in PORTS):continue
        if 'd' in code and 'x' not in code:continue
        table=tuple(func>>(j*4)&15 for j in range(4))
        mask=sum(1<<v for v in set(table))
        if 'x' not in code and len(set(table))!=2:continue
        ins=Instruction(cost,mask,code,table)
        if mask not in group or ins<group[mask]:group[mask]=ins
    for code in ('cx&c~y&^','cx~&c~y&^','xc&x~y&^','x~c&xy&^'):
        z=word(code,X,Y,C,D,65535)
        table=tuple(z>>(j*4)&15 for j in range(4))
        mask=sum(1<<v for v in set(table))
        ins=Instruction(21,mask,code,table)
        if mask not in group or ins<group[mask]:group[mask]=ins
    # Ensure explicitly that the pure mask primitives are present, even
    # when the truth enumerator chose another implementation.
    for code,cost in [('cy&',10),('c~y~&~',10),('cy^',17)]:
        z=word(code,X,Y,C,D,65535)
        table=tuple(z>>(j*4)&15 for j in range(4))
        mask=sum(1<<v for v in set(table))
        group[mask]=Instruction(cost,mask,code,table)
    return tuple(o for o in sorted(group.values())
                 if not any(k!=o.mask and k|o.mask==k and r.cost<=o.cost for k,r in group.items()))

def simplify(cubes):
    kept=[]
    for p,n in sorted(set(cubes),key=lambda v:((v[0]|v[1]).bit_count(),v)):
        if any((p&a)==a and (n&b)==b for a,b in kept):continue
        kept.append((p,n))
    return tuple(kept)

def cofactor(k,x,mask):
    return ((mask^x) if k&1 else 0)|(x if k&2 else 0)
def implies(q,term):
    return any(term&p==p and not term&n for p,n in q)

def preimage(modes,table,x,m):
    pairs=[(cofactor(k,x,m),cofactor(k>>2,x,m)) for k in sorted(set(table))]
    out=[]
    for demand in modes:
        cubes=[]
        for p,n in demand:
            for lo,hi in pairs:
                dis0=(p&~lo)|(n&lo)
                dis1=(p&~hi)|(n&hi)
                if dis0&dis1==0:cubes.append((dis0,dis1))
        if not cubes:return None
        out.append(simplify(cubes))
    return tuple(out)

def basis(n):
    size=1<<n
    m=(1<<size)-1
    return tuple(m//((1<<(1<<i))+1)<<(1<<i) for i in range(n))

@dataclass(frozen=True)
class Task:
    divisors:tuple
    mask:int
    targets:tuple

    def spec(self):
        if self.mask<1 or self.mask&(self.mask+1):raise ValueError('mask')
        if not self.targets or not self.divisors:raise ValueError('empty')
        if min(self.targets+self.divisors)<0 or max(self.targets+self.divisors)>self.mask:raise ValueError('column width')
        return tuple(((v,self.mask^v),) for v in self.targets)

def finish(task,s):
    for i,x in enumerate(task.divisors):
        for inv in (0,1):
            v=x^(task.mask if inv else 0)
            if all(implies(q,v) for q in s):
                return (i,inv)
    if all(implies(q,0) or implies(q,task.mask) for q in s):
        return (-1,sum(1<<j for j,q in enumerate(s) if not implies(q,0)))

def backtrack(task,ops,actions,end):
    demands=[task.spec()]
    for idx,j in actions:
        r=preimage(demands[-1],ops[idx].table,task.divisors[j],task.mask)
        if r is None:raise ValueError('invalid path')
        demands.append(r)
    n=len(task.targets)
    i,start=end
    values=([task.divisors[i]^(task.mask if start else 0)]*n if i>=0
            else [task.mask if start>>k&1 else 0 for k in range(n)])
    program=[]
    for prior,(idx,j) in reversed(list(zip(demands,actions))):
        ins=ops[idx]
        x=task.divisors[j]
        updated=[]
        a=b=0
        for k,(demand,v) in enumerate(zip(prior,values)):
            for u,kind in enumerate(ins.table):
                p=cofactor(kind,x,task.mask);q=cofactor(kind>>2,x,task.mask)
                z=(p&~v)|(q&v)
                if implies(demand,z):
                    a|=(u&1)<<k;b|=((u>>1)&1)<<k
                    updated.append(z)
                    break
            else:raise ValueError('lost witness')
        program.append((ins.code,j,a,b))
        values=updated
    if tuple(values)!=task.targets:raise ValueError('failed reconstruction')
    verify(task,(end,program))
    return end,program

def verify(task,plan):
    (i,start),program=plan
    for k,target in enumerate(task.targets):
        m=task.mask
        def scalar(z):return m if z>>k&1 else 0
        y=scalar(start) if i<0 else task.divisors[i]^(m if start else 0)
        for code,j,a,b in program:
            y=word(code,task.divisors[j],y,scalar(a),scalar(b),m)
        if y!=target:raise ArithmeticError('instruction semantics')
    return True

if __name__=='__main__':
    ops=library()
    print('non-dominated instruction families',len(ops))
    for i,o in enumerate(ops):print(i,o.cost,o.code,sorted(set(o.table)))
