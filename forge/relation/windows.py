"""Build unconstrained local contracts from two simultaneous gate interventions.

A cut is a joint removable cone followed by a bounded observation cone.
All off-path inputs are free. If the roots are correlated through other
parts of the circuit, this over-approximation can only reject solutions.
"""
from specification import Problem,axes,corr,parts,Graph
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import combinations

@dataclass(frozen=True)
class Patch:
    problem:Problem
    roots:tuple
    divisors:tuple
    inner:frozenset
    tail:frozenset
    goal:tuple
    cost:int
    diff:int
    @property
    def footprint(self):return self.inner|self.tail
    def nonlocal_change(self,answer):
        # Check whether either isolated edit would violate the local relation.
        a,b=self.goal
        x,y=answer.run(self.problem)
        return not (self.problem.valid(x,b) and self.problem.valid(a,y))

class Enumerate:
    def __init__(self,g):
        self.g=g
        self.used=defaultdict(set)
        self.sinks={v>>1 for v in g.out}
        self.inputs={}
        self.pred=[1<<i for i in range(g.n+1)]
        self.siblings=defaultdict(set)
        self.next={}
        if len(g.gates)>20000:raise ValueError('circuit size')
        for i,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
            x,y=a>>1,b>>1
            if min(x,y)<=0 or max(x,y)>=i:raise ValueError('noncanonical graph')
            self.inputs[i]=(x,y)
            for k in (x,y):self.used[k].add(i)
            self.pred.append(self.pred[x]|self.pred[y]|(1<<i))
        self.adj={i:self.local(i,3) for i in self.inputs}
    def local(self,v,depth):
        nodes={v};front={v}
        for _ in range(depth):
            more=set()
            for i in front:
                if i in self.inputs:more.update(self.inputs[i])
            front=more-nodes
            nodes.update(front)
        return nodes
    def pairs(self,limit):
        scored=[]
        for i in self.inputs:
            local=Counter()
            # Shared fanout within two levels.
            for u in self.used[i]:
                for j in self.inputs[u]:local[j]+=8
                for v in self.used[u]:
                    for j in self.inputs[v]:
                        local[j]+=2
                        if j in self.inputs:
                            for k in self.inputs[j]:local[k]+=4
            # Shared fanin at one or two levels. Cap very wide buses.
            for k in self.adj[i]:
                near=self.used[k]
                if len(near)>20:continue
                for j in near:
                    local[j]+=2
                    if len(self.used[j])<=6:
                        for v in self.used[j]:local[v]+=1
            saved=[]
            for j,score in local.items():
                if j<=i or (self.pred[j]>>i)&1:continue
                if j not in self.inputs:continue
                common=len(self.adj[i]&self.adj[j])
                if score<8 and common<2:continue
                overlap=len(self.used[i]&self.used[j])
                value=2*min(6,common)+2*overlap+min(score,10)-min(5,len(self.used[i])+len(self.used[j]))
                saved.append((value,-i,-j))
            scored.extend(sorted(saved,reverse=True)[:4])
        for _,i,j in sorted(scored,reverse=True)[:limit]:yield -i,-j

    def below(self,roots,width,bound=24):
        inner=set(roots)
        leaves={x for i in roots for x in self.inputs[i]}
        best=None
        if len(leaves)>width:return None
        while len(inner)<bound:
            eligible=[]
            for x in leaves:
                if x not in self.inputs or x in self.sinks or not self.used[x]<=inner:continue
                u,v=self.inputs[x]
                sharing=int(u in leaves)+int(v in leaves)
                if len(leaves)+1-sharing>width:continue
                # Try to complete reconverging structures before introducing
                # more independent inputs.
                eligible.append((sharing,len(self.used[x]),self.g.level[x],-x))
            if not eligible:break
            k=-max(eligible)[-1]
            inner.add(k)
            leaves.remove(k)
            leaves.update(self.inputs[k])
        if len(inner)<4 or len(leaves)<2:return None
        return frozenset(inner),frozenset(leaves)

    def above(self,roots,depth,inner,leaves,cap):
        tail=set(roots)
        sides=set()
        flag=sum(1<<k for k in roots)
        # Add a user only once all of its root-dependent inputs are covered.
        for _ in range(depth):
            extra={j for k in tail for j in self.used[k]}-tail
            changed=False
            for j in sorted(extra):
                needed=set(self.inputs[j])-tail-leaves
                if any(self.pred[x]&flag or x in inner for x in needed):continue
                if len(sides|needed)+len(leaves)>cap:continue
                if len(tail)>22:break
                tail.add(j);sides.update(needed)
                changed=True
            if not changed:break
        border={x for x in tail if x in self.sinks or not self.used[x]<=tail}
        if not border:raise ArithmeticError('no observed output')
        return frozenset(tail),frozenset(sides),border

    def build(self,roots,width=6,depth=3,cap=8):
        base=self.below(roots,width)
        if not base:return
        inner,leaves=base
        tail,sides,border=self.above(roots,depth,inner,leaves,cap)
        cols=tuple(sorted(leaves))+tuple(sorted(sides))
        mask,truth=axes(len(cols))
        tab=dict(zip(cols,truth))
        def gate(k):
            a,b=self.g.gates[k]
            return (tab[a>>1]^(mask if a&1 else 0)) & (tab[b>>1]^(mask if b&1 else 0))
        for k in sorted(inner):tab[k]=gate(k)
        ordered=sorted(tail-set(roots))
        for k in ordered:tab[k]=gate(k)
        target=[tab[k] for k in sorted(border)]
        goal=tuple(tab[k] for k in roots)
        ok=[]
        for value in range(4):
            for index,k in enumerate(roots):tab[k]=mask if value>>index&1 else 0
            for k in ordered:tab[k]=gate(k)
            legal=mask
            for k,ref in zip(sorted(border),target):
                legal&=~(tab[k]^ref)
            ok.append(legal)
        spec=Problem(truth,tuple(ok),mask)
        if not spec.valid(*goal):raise ArithmeticError('source violates contract')
        diff=corr(ok).bit_count()
        return Patch(spec,roots,tuple(k*2 for k in cols),inner,tail,goal,len(inner),diff)

    def proposals(self,limit=160,depth=3,cap=8):
        bins=defaultdict(list)
        for pair in self.pairs(max(128,limit*6)):
            seen=set()
            for w in (min(cap,6),4):
                obj=self.build(pair,w,depth,cap)
                if obj is None:continue
                p=obj.problem
                if p in seen:continue
                seen.add(p)
                bins[p].append(obj)
        def quality(p):
            items=bins[p]
            weight=max(v.cost for v in items)*(len(items)**.44)
            return weight*(1+.5*bool(items[0].diff))/(len(p.inputs)**.42)
        return [(p,bins[p]) for p in sorted(bins,key=quality,reverse=True)[:limit]]

