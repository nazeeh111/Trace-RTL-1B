"""Solve parts of a recurrent slice with a neural program writer.

Treat the writer's unknowns as TWO wires immediately before an arbitrary
suffix of typed gates. Their joint acceptable values depend on a, b, the
mode, the already built third wire, and the selected state encoding.
Repeated use of the same instruction in a suffix can impose correlations.
Checking the two unary projections would be unsound. A signal used in
the fixed complement of the circuit is also a possible input to the query.
"""
from banks import (cpu,time,raw,sha,random,require,resource,Counter,json,sys,
                     Path,argparse,restore,read,product,np,code as curriculum)
from lab import (Task,Relation,static,direct,arm,library,GATES,program,generate,
                 torch,recover,code as source)
from symbols import flip,variable,parts,op,semantic,basis,scalar
from dataclasses import dataclass
from functools import lru_cache
import itertools


def code():return sha(Path(__file__).read_bytes()+(source()+curriculum()).encode())


def pack(seq):return sum(int(x)<<i for i,x in enumerate(seq))


@dataclass(frozen=True)
class Hole:
    owner:object
    wires:tuple
    steps:tuple
    fixed:int

    @property
    def targets(self):return tuple(j for j in range(3) if j!=self.fixed)

    def finish(self,cols):
        full=basis(self.owner.task.rel.m)[0]
        vals=list(cols)
        for j,c in self.steps:
            g=GATES[j]
            vals[g.out]=g.emit([*vals,variable(0),variable(1),scalar(c)],full)
        return self.owner.task.rel.check(tuple(vals),self.owner.block.witness)

    def bind(self,signals,gates,outputs):
        full=basis(self.owner.task.rel.m)[0]
        values=list(signals)
        def literal(k):
            require(-2<=k<2*len(values),'literal')
            x=values[k//2] if k>=0 else scalar(0)
            return flip(x,full) if k&1 else x
        for i,j,k in gates:
            require(0<=i<j<len(values) and 0<=k<=4,'gate')
            a,b=literal(2*i+(k&1)),literal(2*j+((k>>1)&1))
            values.append(op('xor' if k==4 else 'and',full,a,b))
        cols=list(self.wires)
        for j,x in zip(self.targets,outputs,strict=True):cols[j]=literal(x)
        # This recomputes the complete transition/readout table. It does
        # not trust the compressed problem or any decoder-side proof.
        return self.finish(cols)

    def allowed(self):
        rel=self.owner.task.rel
        b=self.owner.block
        third=semantic(self.wires[self.fixed],2,rel.m)
        steps=self.steps
        m,n=self.targets
        out=[]
        for i,t in enumerate(rel.values):
            phase=(b.witness[rel.indices[i]]>>4)&1
            for row in range(4):
                ok=0
                for digit in range(4):
                    r=[0,0,0,row&1,row>>1,0]
                    r[self.fixed]=(third[i]>>row)&1
                    r[m]=digit&1
                    r[n]=digit>>1
                    for key,mask in steps:
                        h=GATES[key]
                        r[5]=(mask>>i)&1
                        r[h.out]=h.evaluate(r)
                    p,v,z=r[:3]
                    # Include BOTH incoming states on recurrence modes,
                    # regardless of reachability at a particular bit.
                    for state in (0,1) if t.transition else (t.origin,):
                        prev=state^phase
                        y=b.gate[i]&(z^(b.enable[i]&prev))
                        if y!=((t.emit>>(row+state*4))&1):break
                        if t.transition or b.enable[i]:
                            target=(t.transition>>(row+state*4))&1 if t.transition else state
                            if (prev if p else v)!=(target^phase):break
                    else:ok|=1<<digit
                require(ok!=0,'inconsistent required tuple')
                out.append(ok)
        return tuple(out)


@dataclass
class Scaffold:
    task:object
    path:object
    block:object

    def holes(self):
        rel=self.task.rel
        cols=list(self.block.cols)
        # Scan forward from the chosen terminal to expose legal cut
        # points before and after each of the learned gates.
        steps=[]
        if self.path:
            y,_=self.task.run([self.path])
            r=y[0]
            terms=r[18::2]
            chosen=r[19::2]
            cols=[self.task.lib.lower(tuple(int(terms[i]>>(4*j))&15 for i in rel.indices),rel.m)
                    for j in range(3)]
            for pos in reversed(range(len(self.path))):
                mask=pack((int(chosen[i])>>(2+pos))&1 for i in rel.indices)
                steps.append((self.path[pos],mask))
        full=basis(rel.m)[0]
        for i in range(len(steps)+1):
            for k in range(3):
                hole=Hole(self,tuple(cols),tuple(steps[i:]),k)
                require(hole.finish(cols)==self.block,'inconsistent suffix')
                yield hole
            if i==len(steps):break
            j,c=steps[i]
            g=GATES[j]
            cols[g.out]=g.emit([*cols,variable(0),variable(1),scalar(c)],full)


def columns(hole,style):
    rel=hole.owner.task.rel
    b=hole.owner.block
    available=set(parts(hole.wires[hole.fixed]))
    inputs=[variable(0),variable(1)]
    # Reuse signals on the surviving side of the cut, even if they
    # depend on operands. All remaining inputs must be scalars.
    if style!='bare':
        inputs+=sorted(available,key=lambda v:(-len(parts(v)),v))
    words=[pack(v) for v in (b.initial,b.enable,b.gate)]
    words+=[c for _,c in hole.steps]
    relevant=sorted(t[1] for z in hole.wires for t in parts(z) if t[0]=='s')
    basis_words=list(basis(rel.m)[1])
    # A separate family of tests can re-encode local functions by
    # their cofactors. These are directly synthesized at control width.
    cofs=[]
    for j in hole.targets:
        vals=semantic(hole.wires[j],2,rel.m)
        cofs.extend(pack((t>>i)&1 for t in vals) for i in range(4))
    if style=='factor':words+=cofs+relevant+basis_words
    else:words+=relevant+basis_words+cofs
    inputs+=list(map(scalar,words))
    support=[]
    seen={0,(1<<(4*len(rel.values)))-1}
    for e in inputs:
        digits=semantic(e,2,rel.m)
        x=sum(int(q)<<(4*i) for i,q in enumerate(digits))
        if x in seen:continue
        seen.update((x,x^((1<<(4*len(digits)))-1)))
        support.append((e,x))
    return support


def reduce_problem(allowed,pool,maximum):
    # Merge rows only by intersecting permissible two-bit responses.
    # Discard redundant inputs without changing satisfiability.
    active=[i for i,x in enumerate(allowed) if x!=15]
    if not active:return
    words=[pack(x>>i&1 for _,x in pool) for i in active]
    def collapse(mask):
        accepted={}
        for v,i in zip(words,active,strict=True):
            sig=v&mask
            k=accepted.get(sig,15)&allowed[i]
            if not k:return
            accepted[sig]=k
        return accepted
    mask=(1<<len(pool))-1
    require(collapse(mask),'missing complete support')
    for i in reversed(range(len(pool))):
        # Preserve primary inputs while reducing a second, redundant
        # representation to a bounded query. The writer can drop them.
        if i<2:break
        shrunk=mask^(1<<i)
        if collapse(shrunk):mask=shrunk
    if mask.bit_count()>maximum:return
    terms=[i for i in range(len(pool)) if mask>>i&1]
    c=collapse(mask)
    if not 0<len(c)<=256:return
    patterns=sorted(c)
    signals=tuple(pool[i][0] for i in terms)
    xs=tuple(pack(x>>i&1 for x in patterns) for i in terms)
    ys=tuple(pack(c[x]>>i&1 for x in patterns) for i in range(4))
    return signals,(xs,ys,(1<<len(c))-1)


@dataclass
class Query:
    hole:Hole
    style:str
    signals:tuple
    task:tuple

    @property
    def id(self):return sha(raw(self.task))

    def bind(self,solution):
        return self.hole.bind(self.signals,solution['gates'],solution['roots'])


def queries(s,styles=('reuse','factor'),maximum=8,middle=False):
    seen=set()
    for h in s.holes():
        if not middle and len(h.steps) not in (0,len(s.path or ())):continue
        allowed=h.allowed()
        for name in styles:
            result=reduce_problem(allowed,columns(h,name),maximum)
            if result is None:continue
            inputs,t=result
            key=inputs,t,h.fixed,h.steps
            if key in seen:continue
            seen.add(key)
            yield Query(h,name,inputs,t)


def build(task,width,method,net):
    if method=='static':p,b,_,_=program(task,width,None)
    elif method=='root':p,b,_,_=program(task,width,())
    else:
        sel,_=generate(task,width,method,net,method)
        p,b,_,_=sel[0]
    return Scaffold(task,p,b)


def train(row,lib,net,method):
    width=row['width']
    rel=Relation(restore(row),arm(row))
    task=Task(rel,lib)
    return build(task,width,method,net)


def check(a):
    t=cpu()
    torch.set_num_threads(1)
    net=recover(a.policy)[0]
    book=read(a.book)
    lib=library()
    seen=set()
    stats=Counter()
    dims=Counter()
    rows=Counter()
    for j,row in enumerate(book['parts']['train'][:a.take]):
        for m in ('static','root','catalogue','mapping'):
            s=train(row,lib,net if m=='mapping' else None,m)
            h=set()
            for z in queries(s,middle=True):
                h.add(len(z.hole.steps))
                seen.add(z.id)
                n=z.task[2].bit_length()
                dims[len(z.signals)]+=1
                rows[n]+=1
                stats.update(questions=1,rows=n,multi=int(sum(v.bit_count() for v in z.task[1])>n))
            stats.update(scaffolds=1,depths=len(h),missing=int(not h))
        if j<2 or j%16==15:print(j,len(seen),dict(stats),dict(dims),round(cpu()-t,3),flush=True)
    print(dict(rows),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('policy',type=Path)
    p.add_argument('--take',type=int,default=128)
    check(p.parse_args())
