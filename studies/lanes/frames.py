"""Recover control-dependent truth tables aligned across a word.

Starting from a Yosys word, expand synchronous groups of bitwise cells
to obtain candidate cuts. An independent evaluator follows the actual
AIG to the boundary of each proposed cut. This rejects guesses whose
frontier did not intercept every path. A shared implementation is legal
only if it satisfies every realized data row in every lane. Scalar
controls are not assumed exclusive, including scalar comparison results.
"""
from pathlib import Path
import sys,math,time,itertools
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'cubes'))
from wordcuts import (Compiler,module,source,json,ancestors,Graph,Counter,sha,raw,require,
                      argparse,tempfile)
from dataclasses import dataclass
from collections import deque
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes())


@dataclass(frozen=True,slots=True)
class Scope:
    words:tuple
    controls:tuple


def gather(columns,shared):
    words=[]
    scalars=list(shared)
    for xs in columns:
        if len(set(xs))==1:scalars.append(xs[0])
        else:words.append(tuple(xs))
    return Scope(tuple(dict.fromkeys(words)),tuple(dict.fromkeys(scalars)))


def descend(comp,scope,k):
    pins=scope.words[k]
    j=comp.driver.get(pins[0])
    if j is None or any(comp.driver.get(x)!=j for x in pins):return
    if comp.kind[j] not in ('and','or','xor','xnor','not','pos','mux','pmux'):return
    c=comp.conn[j]
    w=len(c['Y'])
    if len(c['A'])!=w or (('B' in c) and len(c['B'])%w):return
    use={v:u for u,v in enumerate(c['Y'])}
    words=[c['A']]
    b=c.get('B',())
    words.extend(b[i:i+w] for i in range(0,len(b),w))
    signals=[tuple(group[use[x]] for x in pins) for group in words]
    return gather(scope.words[:k]+tuple(signals)+scope.words[k+1:],scope.controls+tuple(c.get('S',())))


def levels(comp,seed,budget,limit):
    stack=deque([(gather([tuple(seed)],()),0)])
    explored=set()
    while stack and len(explored)<budget:
        scope,depth=stack.popleft()
        if scope in explored:continue
        explored.add(scope)
        if depth:yield scope,depth
        if depth>=limit or len(scope.words)>11:continue
        for k in range(len(scope.words)):
            child=descend(comp,scope,k)
            if child is not None:stack.append((child,depth+1))


def scalars(comp,sig,cap):
    """Enumerate two shared boundaries, retaining complex cones as atoms."""
    g=comp.g
    existing=tuple(sorted({x>>1 for x in comp.vec(sig) if x>1}))
    support=[g.support(2*x) for x in existing]
    projected=set()
    for x,s in zip(existing,support,strict=True):
        if s is not None and len(s)<=cap:projected.update(s)
        else:projected.add(x)
    a=tuple(sorted(projected))
    if len(a)<=cap:yield a
    if len(existing)<=cap and existing!=a:yield existing


@lru_cache(maxsize=128)
def basis(n):
    require(0<=n<=17,'mask overflow')
    full=(1<<(1<<n))-1
    return full,tuple((full//((1<<(1<<k))+1))<<(1<<k) for k in range(n))


class Gap(ValueError):pass


def column(g,root,atoms,full):
    seen=dict(atoms)
    seen[0]=0
    def rec(x):
        q=x>>1
        if q not in seen:
            if q<=g.n:raise Gap('open cone')
            a,b=g.gates[q]
            seen[q]=rec(a)&rec(b)
        return seen[q]^(full if x&1 else 0)
    return rec(root)


def lift(g,roots,words,globals_):
    """Union local obligations. Equal inputs impose equality of their bits.

    A mismatch between lanes rejects the whole group. No care condition
    may depend on a downstream output or unspecified external behavior.
    """
    d,m=len(words),len(globals_)
    full,sig=basis(d+m)
    shared=dict(zip(globals_,sig[d:],strict=True))
    zero=one=0
    for i,y in enumerate(roots):
        env=dict(shared)
        env[0]=0
        allowed=full
        for k,word in enumerate(words):
            x=word[i]
            v=sig[k]^(full if x&1 else 0)
            q=x>>1
            if q in env:allowed&=full^(env[q]^v)
            else:env[q]=v
        truth=column(g,y,env,full)
        zero|=(full^truth)&allowed
        one|=truth&allowed
        if one&zero:raise Gap('incompatible lanes')
    need=(1<<(1<<d))-1
    cols=tuple(((zero>>(j<<d))&need,(one>>(j<<d))&need) for j in range(1<<m))
    return cols


@dataclass(frozen=True,slots=True)
class Frame:
    roots:tuple
    words:tuple
    globals:tuple
    rows:tuple
    saved:int
    stage:int
    index:int

    @property
    def d(self):return len(self.words)

    @property
    def m(self):return len(self.globals)

    @property
    def width(self):return len(self.roots)

    def signature(self):
        return sha(raw([self.roots,self.words,self.globals,self.rows]))

    def describe(self):
        return dict(sha=self.signature(),data=self.d,controls=self.m,width=self.width,
                    saved=self.saved,response=len(set(self.rows)),stage=self.stage,index=self.index)


def saved_nodes(g,active,roots,words,sig):
    private={x>>1 for x in roots}
    border={x>>1 for row in words for x in row}|set(sig)
    common=ancestors(g,[2*x for x in border])
    if private&common or min(private)<=g.n:return 0
    seen=set()
    stack=[x>>1 for x in g.out]
    while stack:
        v=stack.pop()
        if v<=g.n or v in seen or v in private:continue
        seen.add(v)
        stack.extend(y>>1 for y in g.gates[v])
    return len(active-seen-common)


def groups(comp,minimum=4):
    live=ancestors(comp.g,comp.g.out)
    used=set()
    for i in reversed(comp.order):
        y=tuple(comp.conn[i]['Y'])
        if len(y)<minimum or len(y)>256:continue
        roots=tuple(comp.vec(y))
        if roots in used or not all(x>>1 in live and x>>1>comp.g.n for x in roots):continue
        if len(set(x>>1 for x in roots))!=len(y):continue
        used.add(roots)
        yield i,y,roots


def panels(comp,*,data=6,controls=9,groups_cap=32,rounds=13,steps=420):
    g=comp.g
    active={x for x in ancestors(g,g.out) if x>g.n}
    seen=set()
    status=Counter()
    frames=[]
    for j,y,roots in itertools.islice(groups(comp),groups_cap):
        status['targets']+=1
        for scope,depth in levels(comp,y,steps,rounds):
            status['levels']+=1
            if not 1<=len(scope.words)<=data:continue
            words=tuple(tuple(comp.vec(w)) for w in scope.words)
            for sig in scalars(comp,scope.controls,controls):
                if not sig or len(words)+len(sig)>16:continue
                idx=(roots,words,sig)
                if idx in seen:continue
                seen.add(idx)
                status['attempts']+=1
                try:rows=lift(g,roots,words,sig)
                except Gap as e:
                    status[str(e)]+=1
                    continue
                count=saved_nodes(g,active,roots,words,sig)
                if count<max(8,len(y)):continue
                frames.append(Frame(roots,words,sig,rows,count,depth,j))
                status['frames']+=1
    return sorted(frames,key=lambda s:(-s.saved,s.d,s.m,s.signature())),dict(status)


def trial(a):
    for name in a.only:
        t=time.process_time()
        top,m=module(source(a.inputs,name))
        for v in a.mode:
            comp=Compiler(m,mode=v)
            try:g=comp.run()
            except ValueError as e:
                print(top,v,'unsupported',str(e),flush=True)
                continue
            options,meta=panels(comp,steps=a.steps)
            print(top,v,g.score(),meta,round(time.process_time()-t,4),flush=True)
            for i,p in enumerate(options[:a.show]):
                print(i,p.index,comp.kind[p.index],p.stage,p.width,p.saved,p.d,p.m,len(set(p.rows)),
                      p.signature()[:8],flush=True)
                if i<a.verbose:
                    print('data',[[x[:2],x[-1]] for x in p.words],'controls',p.globals,
                          'logic',[(hex(a),hex(b)) for a,b in list(dict.fromkeys(p.rows))[:15]])


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('inputs',type=Path)
    q.add_argument('--only',nargs='+',required=True)
    q.add_argument('--mode',nargs='+',type=int,default=[1,3])
    q.add_argument('--show',type=int,default=6)
    q.add_argument('--verbose',type=int,default=0)
    q.add_argument('--steps',type=int,default=420)
    trial(q.parse_args())
