"""Guarded word-level extraction. Uses the independent agent's compiler as a common backend."""
from collections import defaultdict
from dataclasses import dataclass,asdict
from predicate import Predicates
from compiler import Compiler,extend
from passes import share,prefix_xor
from graph import balanced,chunks

@dataclass(frozen=True)
class Plan:
    stride:int=2
    orprop:bool=False
    cmp:int=2
    scan:int=2
    invert:bool=False
    rotate:int=0
    mode:int=1
    masks:bool=True
    cse:bool=True

class Datapath(Compiler):
    def __init__(self,module,plan=Plan(),model=None,beam=5,seed=21):
        super().__init__(module,plan.mode)
        self.g=Predicates(self.g.n,model,beam,seed)
        self.plan=plan
        self.g.enabled=plan.masks
        self.pmux={}
        self.before={}
        self.phase=0

    def run(self):
        g=self.g
        try:
            for i in self.order:self.emit(i)
            self.before=self.values.copy()
            out=self.vec(self.outputs)
            pool=[self.values[x] for i in self.order for x in self.conn[i].get('S',())]
            for i in self.order:
                if len(self.conn[i]['Y'])==1:pool.extend(self.vec(self.conn[i]['Y']))
            g.freeze(out,pool)
            count=share(self)
            if self.plan.masks:count+=self.expose()
            if self.plan.scan:count+=self.parallels()
            if self.plan.cse:count+=self.extras()
            self.phase=1
            if count:
                for i in self.order:self.emit(i)
            g.out=self.vec(self.outputs)
            return g.prune()
        finally:g.close()

    def extras(self):
        return 0

    def expose(self):
        g=self.g
        count=0
        guards=self.care()
        for i in self.order:
            if i in self.override:continue
            c=self.conn[i]
            kind=self.kind[i]
            b=guards[i]
            if b==1:continue
            if kind=='pmux':
                sig=self.vec(c['S'])
                if not g.disjoint(sig):continue
                changed=False
                repl=[]
                for x in sig:
                    v=g.separator(g.AND(b,x^1),g.AND(b,x),x)
                    repl.append(v)
                    changed|=(v!=x)
                if changed:
                    self.pmux[i]=repl;count+=1
            if len(c['Y'])!=1 or kind in ('mux','pmux'):continue
            x=self.values[c['Y'][0]]
            if g.level[x>>1]<2:continue
            v=g.separator(g.AND(b,x^1),g.AND(b,x),x)
            if v!=x:
                self.override[i]=[v]
                count+=1
        return count

    def parallels(self):
        """Parallel-prefix DAG for nested linear reductions."""
        ops=defaultdict(list)
        for i in self.order:
            if self.kind[i] not in ('reduce_xor','reduce_xnor'):continue
            a=self.conn[i]['A']
            if len(set(a))==len(a) and len(a)>1:ops[len(a)].append(i)
        done=set()
        record={}
        for n in sorted(ops,reverse=True):
            for i in ops[n]:
                if i in done:continue
                keys=set(self.conn[i]['A'])
                seq=[i];terms=[]
                for m in range(n-1,1,-1):
                    z=next((j for j in ops[m] if j not in done and set(self.conn[j]['A'])<keys),None)
                    if z is None:break
                    nxt=set(self.conn[z]['A'])
                    terms.append(next(iter(keys-nxt)))
                    seq.append(z);keys=nxt
                if len(seq)<4:continue
                done.update(seq)
                ls=[self.g.parity(self.vec(self.conn[seq[-1]]['A']))]+self.vec(terms[::-1])
                ys=prefix_xor(self.g,ls,self.plan.scan)
                for j,y in zip(seq[::-1],ys):
                    record[j]=[y^int(self.kind[j]=='reduce_xnor')]+[0]*(len(self.conn[j]['Y'])-1)
        self.override.update(record)
        return len(record)

    def add(self,a,b,cin=0):
        if not self.plan.stride:return super().add(a,b,cin)
        g=self.g
        n=len(a)
        p=[g.XOR(x,y) for x,y in zip(a,b)]
        q=[g.OR(x,y) for x,y in zip(a,b)] if self.plan.orprop else p
        gen=[g.AND(x,y) for x,y in zip(a,b)]
        stride=self.plan.stride
        intervals={}
        def segment(lo,hi):
            if hi==lo+1:return gen[lo],q[lo]
            if (lo,hi) not in intervals:
                mid=(lo+hi)//2
                u,r=segment(lo,mid)
                v,s=segment(mid,hi)
                intervals[lo,hi]=(g.OR(v,g.AND(s,u)),g.AND(r,s))
            return intervals[lo,hi]
        carries=[cin]
        for k in range(1,n+1):
            # A boundary connects an earlier carry to a prefix of this word.
            # Every (lo,hi] subproblem is shared by its enclosing intervals.
            width=1
            if k%stride==0:
                u=k//stride
                width=stride*min(u&-u,max(1,u//2))
            y,t=segment(k-width,k)
            carries.append(g.OR(y,g.AND(t,carries[k-width])))
        return [g.XOR(x,y) for x,y in zip(p,carries)],carries[-1]

    def compare(self,i):
        g=self.g
        c=self.conn[i];params=self.params[i]
        op=self.kind[i]
        sa,sb=params.get('A_SIGNED',0),params.get('B_SIGNED',0)
        n=max(len(c['A']),len(c['B']))
        a=extend(self.vec(c['A']),n,sa)
        b=extend(self.vec(c['B']),n,sb)
        if sa and sb:a[-1]^=1;b[-1]^=1
        if op in ('gt','le'):a,b=b,a
        def merge(low,high):
            u,e=low;v,f=high
            return (g.OR(v,g.AND(f,u)),g.AND(e,f))
        nodes=[]
        for x,y in zip(a,b):
            t=g.AND(x^1,y)
            f=g.OR(x^1,y) if self.plan.orprop else g.XOR(x,y)^1
            # t or (f and borrow) = (~x & y) or ((~x | y) & borrow).
            nodes.append((t,f))
        groups=[]
        for group in chunks(nodes,self.plan.cmp):
            acc=group[0]
            for z in group[1:]:acc=merge(acc,z)
            groups.append(acc)
        bit=balanced(groups,merge,(0,1))[0]^int(op in ('ge','le'))
        return [bit]+[0]*(len(c['Y'])-1)

    def shift(self,a,b,right,fill):
        if not self.plan.rotate or len(a)<4 or not any(x>1 for x in a):
            return super().shift(a,b,right,fill)
        n=len(a)
        stages=[(min(1<<j,n),bit) for j,bit in enumerate(b)]
        if self.plan.rotate<0:stages.reverse()
        else:
            k=self.plan.rotate%len(stages)
            stages=stages[k:]+stages[:k]
        for d,s in stages:
            pad=[fill]*d
            z=a[d:]+pad if right else pad+a[:n-d]
            a=[self.g.MUX(s,u,v) for u,v in zip(a,z)]
        return a

    def emit(self,i):
        kind=self.kind[i]
        c=self.conn[i]
        if i not in self.override:
            if self.plan.cmp and kind in ('gt','ge','lt','le'):
                self.values.update(zip(c['Y'],self.compare(i)))
                return
            if self.phase and i in self.pmux:
                # Keep original controls when constructing the original fallback.
                # Use a deterministic priority expansion for the cared states.
                g=self.g;n=len(c['Y'])
                sel=self.pmux[i]
                arms=chunks(self.vec(c['B']),n)
                off=g.ANY(sel)^1
                a=self.vec(c['A'])
                z=[g.ANY([g.AND(off,a[k])]+[g.AND(s,arm[k]) for s,arm in zip(sel,arms)]) for k in range(n)]
                self.values.update(zip(c['Y'],z))
                return
        return super().emit(i)
