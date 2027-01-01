"""Compile small *joint* arithmetic obligations for an instruction family.

A code is a pair of bits emitted concurrently by the writer. Its meaning
on each lane is a transition on one bit of state, together with one
readout. The decoder and its phase may vary by instruction. Missing
commands are tested after synthesis by exhaustive programming. There
are no unspecified opcodes in the final design.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'challenger'))
from dual_word import (Site,Graph,Block,carries,Control,lut,raw,sha,cpu,torch,processor,
        require,dataclass,replace,Counter,rtl,probes,methods,combine,Assembly,
        Bypass,measure,reference,mask,invert,json)
from algebra import CODES,laws
from variants import attach,tree_of
from adaptive_correlated import signed as direction
from dataclasses import asdict
from itertools import product,combinations
from functools import lru_cache
import argparse,resource
sys.path.insert(0,str(HERE.parent.parent/'forge/relation'))
from specification import axes,Problem,Solution

def status(r):
    return (r.origin,r.transition,r.emit,int(r.flag),r.end)


def bit(x,i):return (x>>i)&1


@dataclass(frozen=True)
class Law:
    k:int
    readout:int
    mode:str

    def relation(self,rule):
        return options(self,status(rule))


@lru_cache(32768)
def options(law,task):
    """For each orientation retain all admissible *paired* row answers.

    A 'hold' operation may consume a constant state if it restores that
    state for every local operand pair. 'gate' explicitly disconnects the
    state in local logic modes. A scalar comparison remains an obligation
    at the final position, even when the word contribution is blank.
    """
    start,change,show,flag,end=task
    require(law.mode in ('hold','gate','both') and 0<=law.k<6 and
            1<=law.readout<=14 and start in (0,1) and flag in (0,1) and
            all(0<=t<=255 for t in (change,show,end)),'operation')
    if flag and show:return ()
    if not change and (flag or (show>>4)!=(show&15)):return ()
    candidates=[]
    for phase in (0,1):
        enabled=(not flag and (law.mode=='hold' or (show>>4)!=(show&15)))
        if law.mode=='both' and change and not flag:enabled=True
        for inv in ((0,1) if law.mode=='both' and not enabled and not flag else (0,)):
            pos=[]
            for j in range(4):
                allowed=0
                for pair,op in enumerate(CODES[law.k]):
                    for s in ((0,1) if change else (start,)):
                        c=s^phase
                        y=0 if flag else bit(law.readout,pair)^(c if enabled else inv)
                        if y!=bit(show,j+4*s):break
                        if not change and not enabled:continue
                        z=c if op==1 else op>>1
                        if (z^phase)!=(bit(change,j+4*s) if change else s):break
                    else:allowed|=1<<pair
                pos.append(allowed)
            if all(pos):
                cert=(phase,int(enabled),inv)
                # Remove duplicate interpretations, retaining a deterministic
                # orientation. Keep a different terminal truth table.
                if not any(k[0]==tuple(pos) and (not flag or k[1][0]==phase) for k in candidates):
                    candidates.append((tuple(pos),cert))
    return tuple(candidates)


def catalog():
    # Include two operand addition itself, AND/OR propagation, and
    # redundant-code laws with either a free or a fixed output polarity.
    laws()
    for mode in ('hold','gate','both'):
        for k,r in ((1,10),(2,12),(0,10),(3,6),(1,2),(2,4),(4,2),(5,2)):
            for flip in (0,15):
                yield Law(k,r^flip,mode)


def domain(values):
    return tuple(dict.fromkeys(status(t) for t in values))


def recover(task):
    from workloads import Rule
    a,b,c,d,e=task
    return Rule(a,c,b,d,e)


@lru_cache(512)
def pack(words):
    m,xy=axes(2+words)
    return Problem(xy,(m,)*4,m)


def answers(law,program,n,keys,phases=(0,)):
    """Program every control setting, even ones not used in the query."""
    relation=pack(n)
    a,b=program.run(relation)
    keys=tuple(keys)
    choices={}
    for s in keys:
        ops=options(law,s)
        hits=[]
        for j in range(1<<n):
            outs=tuple(bit(a,4*j+k)+2*bit(b,4*j+k) for k in range(4))
            for z in phases:
                for masks,orient in ops:
                    if all(bit(v,outs[k^z]) for k,v in enumerate(masks)):
                        hits.append((j,*orient,z))
        choices[s]=tuple(hits)
    return choices


def literal_cost(w,v,mode):
    # v indexes groups of target opcodes. Reuse cheap decoder masks.
    # A programmed control pin can be tied to a constant at no cost.
    if w in (0,(1<<v)-1):return 0
    if not v&(v-1):
        for j in range(v.bit_length()-1):
            q=mask(bit(i,j) for i in range(v))
            if w in (q,((1<<v)-1)^q):return 1
    k=min(w.bit_count(),v-w.bit_count())
    return (4+k if not mode else 4+min(k,4))


def assign(keys,choices,n,mode=0):
    """Coordinate descent minimizes the number of distinct decoder pins.

    All candidate values of each coordinate are complete certificates.
    Changing one code cannot change another instruction's behavior.
    """
    groups=tuple(dict.fromkeys(keys))
    unique={s:choices[s] for s in groups}
    require(all(unique.values()) and n<=8,'incomplete program')
    take={s:min(opts,key=lambda z:(z[0].bit_count(),sum(z[1:]),z)) for s,opts in unique.items()}
    full=(1<<len(keys))-1
    def cost():
        vals=[take[s] for s in keys]
        vectors=[mask(bit(q[0],i) for q in vals) for i in range(n)]
        vectors.extend((mask(s[0]^q[1] for s,q in zip(keys,vals,strict=True)),
                        mask(q[2] for q in vals),mask(q[3] for q in vals),
                        mask(q[4]&1 for q in vals),mask(q[4]>>1 for q in vals)))
        distinct={min(k,k^full) for k in vectors}
        return (sum(literal_cost(h,len(keys),mode) for h in distinct),len(distinct),sum(map(int.bit_count,distinct)))
    for _ in range(2):
        for s,vals in unique.items():
            if len(vals)==1:continue
            def score(q):
                take[s]=q
                return (cost(),q)
            take[s]=min(vals,key=score)
    return tuple(take[s] for s in keys)


def interpret(law,u,v,c):
    # Independent, direct scalar evaluation of the physical carry gates.
    if law.k==0:y=c if u else v
    elif law.k==1:y=v|(u&c)
    elif law.k==2:y=v&(u|c)
    elif law.k==3:y=(u&v)|(u&c)|(v&c)
    elif law.k==4:y=(v&(u^1))|(u&(v^1)&c)
    elif law.k==5:y=((v^1)|u)&((u^1)|v|c)
    else:raise ValueError('unknown code')
    return bit(law.readout,u+2*v),y


@dataclass(frozen=True)
class Cell:
    law:Law
    n:int
    program:Solution
    codes:tuple
    values:tuple

    @property
    def initial(self):
        return tuple(t.origin^q[1] for t,q in zip(self.values,self.codes,strict=True))

    def check(self):
        """Independent row simulation and the state induction step."""
        require(0<=self.n<=8 and len(self.values)==len(self.codes)>0,'shape')
        for t,(j,phase,enabled,inv,z) in zip(self.values,self.codes,strict=True):
            require(0<=z<4 and 0<=j<1<<self.n and all(i in (0,1) for i in (phase,enabled,inv)),'certificate')
            require((not t.flag or not t.emit) and
                    (t.transition or (not t.flag and t.emit&15==t.emit>>4)),'operation type')
            for a,b,s in product((0,1),repeat=3):
                if not t.transition and s!=t.origin:continue
                vals=[a^(z&1),b^(z>>1)]+[bit(j,k) for k in range(self.n)]
                for i,l,k in self.program.gates:
                    require(0<=i<l<len(vals) and 0<=k<=4,'gate index')
                    vals.append(vals[i]^vals[l] if k==4 else (vals[i]^(k%2))&(vals[l]^(k//2)))
                def read(q):
                    require(-2<=q<2*len(vals),'bad root')
                    return (0 if q<0 else vals[q//2])^(q&1)
                r,c=interpret(self.law,*map(read,self.program.roots),s^phase)
                y=0 if t.flag else r^((s^phase) if enabled else inv)
                i=a+2*b+4*s
                require(y==bit(t.emit,i),'readout certificate')
                if t.transition or enabled:
                    require((c^phase)==(bit(t.transition,i) if t.transition else s),'state certificate')
                if t.flag:
                    aligned=invert(t) if phase else t
                    require(bit(aligned.end,a+2*b+4*(s^phase))==bit(t.end,i),'terminal certificate')
        return self

    def render(self,ctrl,words,tree,policy=None,extra=None):
        require(not policy,'different policy')
        self.check()
        g=ctrl.g
        a,b=words
        pins=[ctrl.signal(bit(q[0],j) for q in self.codes) for j in range(self.n)]
        ah=ctrl.signal(q[4]&1 for q in self.codes)
        bh=ctrl.signal(q[4]>>1 for q in self.codes)
        u,v=zip(*(self.program.emit(g,[g.XOR(x,ah),g.XOR(y,bh),*pins]) for x,y in zip(a,b,strict=True)))
        start=ctrl.signal(self.initial)
        active=ctrl.signal(q[2] for q in self.codes)
        inv=ctrl.signal(q[3] for q in self.codes)
        show=ctrl.signal(not t.flag for t in self.values)
        if extra is not None:show=g.AND(show,ctrl.choose(extra))
        states=carries(g,start,u[:-1],v[:-1],tree,self.law.k)
        results=[]
        for p,z,c in zip(u,v,states,strict=True):
            r=lut(g,self.law.readout,(p,z))
            y=g.XOR(r,g.MUX(active,inv,c))
            results.append(g.AND(show,y))
        if any(t.flag for t in self.values):
            terms=[(invert(t) if q[1] else t).end if t.flag else 0
                   for t,q in zip(self.values,self.codes,strict=True)]
            def terminal(c):
                return ctrl.choose(lut(g,end,(a[-1],b[-1],c)) for end in terms)
            flag=g.MUX(states[-1],terminal(0),terminal(1))
            results[0]=g.OR(flag,results[0])
        return results

    def graph(self,n,tree,policy=None):
        return Block.graph(self,n,tree,policy)

