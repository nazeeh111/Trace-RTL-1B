"""Grammar of whole-word construction decisions and paired interventions.

A program describes a circuit construction, not an index into a catalogue
of measured graphs. The grammar combines a response decoder with a carry
layout, routing digits and a choice of where to hand the word across.
"""
from dataclasses import dataclass,astuple,replace
import random
from pathlib import Path
from adaptive_joint import (Choice,Basis,Form,Builder as BasicBuilder,require,sha,raw,recipe,stage,
    DigitPlan,parse,carry,code as constructor)
from adaptive_exchange import build as exchange,code as reshape
from adaptive_correlated import Directed,signed


def code():return sha(Path(__file__).read_bytes()+(constructor()+reshape()).encode())


# Zero is a compact, conventional basis implementation with the segmented
# early prefix selected explicitly by hand() below. Each value is an
# exclusive integer upper bound for one decision.
LEVELS=(4,2,2,2,2,2,4,4,4,6,5,3)
KEYS=('decoder','axis','negative','algebra','pulse','terminal','tree','step','span',
    'path','shape','handoff')


@dataclass(frozen=True)
class Action:
    decoder:int=0
    axis:int=0
    negative:int=0
    algebra:int=0
    pulse:int=0
    terminal:int=0
    tree:int=0
    step:int=0
    span:int=0
    path:int=0
    shape:int=0
    handoff:int=0

    def normalize(self):
        require(all(type(j) is int and 0<=j<k for j,k in zip(astuple(self),LEVELS,strict=True)),'action')
        a=self
        if self.tree!=3:a=replace(a,step=0,span=0)
        if self.path==0:a=replace(a,shape=0)
        return a

    def core(self):
        opts=dict(axis=self.axis,neg=self.negative,algebra=1+self.algebra,last=1-self.terminal)
        if self.decoder<2:return Basis(**opts,order=self.decoder,pulse=self.pulse)
        if self.decoder==2:return Choice(**opts,drive=self.pulse)
        return Form(**opts,origin=1+self.pulse,implementation=self.pulse)

    def layout(self,w):
        if self.tree<3:return ('linear','early','bk')[self.tree]
        # Keep the ripple paths through all inconsequential partial sums.
        # Bypass a segment only at the chosen segment boundaries. An
        # individual full prefix remains legal at any chosen width.
        jump=2+self.step
        stop=((self.span+1)*(w-1)+2)//4
        return (tuple(jump if j%jump==0 and j<=stop else 1 for j in range(1,w)),0)

    def plan(self,site):
        require(self.normalize()==self,'unnormalized implementation')
        q,t=self.core(),self.layout(site.w)
        if not site.d:
            require(self.path==self.shape==self.handoff==0,'non-moving ALU')
            return dict(recipe(q,t),flow='pure')
        k=site.d.k
        require(k in (4,5),'outside calibrated widths')
        position=(1,0,-1)[self.handoff]
        if self.path==0:
            return recipe(q,t,'serial','rotate1.'+str((k+1)//2),position)
        if self.path in (1,2):
            if self.shape==4:
                if k==5:m,b=(5,0,24,2),(0,31,0,0)
                else:m,b=(12,2,1),(12,2,1)
                z=DigitPlan(m,b,decode=0 if k==5 else 2)
                if self.path==1:z=Directed(**vars(z),style=2)
            else:
                scheme=('head','binary','pairs','middle')[self.shape]
                z=signed(k,scheme)
                if self.path==2:z=DigitPlan(z.masks,z.debits,decode=2)
            return recipe(q,t,'serial',z,position)
        if self.path==3:
            cuts=((k+1)//2,k//2,0,(k+1)//2,k//2)
            net=stage(k,'debit' if self.shape>=3 else 'binary',cut=cuts[self.shape],fuse=int(self.shape>=3))
            return recipe(q,t,'join',net,(0,1,2)[self.handoff])
        if self.path==4:
            cut=((k+1)//2,k//2,0,k-1,(k+1)//2)[self.shape]
            net=stage(k,'debit' if self.shape!=4 else 'binary',cut=cut,fuse=1)
            return recipe(q,t,'serial',net,position)
        if self.path==5:
            return dict(recipe(q,t),flow='exchange',shape=self.shape,mode=self.handoff)
        raise ValueError('path')

    def edit(self,j,x):
        return replace(self,**{KEYS[j]:x}).normalize()


def uniform(rng):
    return Action(*(rng.randrange(k) for k in LEVELS)).normalize()


def hand():
    return tuple(Action(tree=j) for j in (0,1,2))


def regular():
    return tuple(recipe(q,t) for q,t in (('flat1','linear'),('flat2','bk'),('mixed','published')))


def opportunity(a,rng):
    # Within-source interventions around a frozen pivot. Test both a
    # route swap at matched core and a topology swap at matched route.
    for path in (0,1,2,3,4,5):
        yield replace(a,path=path).normalize()
    for tree in (0,1,2,3):
        yield replace(a,tree=tree,step=rng.randrange(4),span=rng.randrange(4)).normalize()
    for decoder in (0,1,2,3):
        yield replace(a,decoder=decoder).normalize()
    for j in (1,2,3,4,5,10,11):
        yield a.edit(j,(getattr(a,KEYS[j])+1)%LEVELS[j])


def interventions(row,limit,moving=True):
    require(12<=limit<=60,'intervention count')
    rng=random.Random('bond.1/'+row['digest'])
    # A hand-selected historical anchor, a matched construction at a
    # new boundary, a random constructive probe and their interventions.
    a=uniform(rng)
    b=replace(Action(tree=1),path=rng.choice((1,2,3,4,5))).normalize()
    keys=list(opportunity(a,rng))
    pivot=list(opportunity(b,rng))
    rng.shuffle(keys)
    rng.shuffle(pivot)
    exact=[replace(a,path=j).normalize() for j in range(6)]
    candidates=[*hand(),b,uniform(rng),*exact,*[z for pair in zip(keys,pivot,strict=True) for z in pair]]
    candidates.extend(uniform(rng) for _ in range(4*limit))
    if not moving:candidates=[replace(a,path=0,shape=0,handoff=0) for a in candidates]
    chosen=list(dict.fromkeys(candidates))[:limit]
    require(len(chosen)==limit,'intervention coverage')
    return chosen


class Builder(BasicBuilder):
    def emit(self,plan,**kw):
        if plan.get('flow')!='exchange':return super().emit(plan,**kw)
        require(self.site.d and not self.site.taps,'movement support')
        return exchange(self.site,self.block(parse(plan['cell'])),carry(self.site.w,plan['tree']),
            plan['shape'],plan['mode'])

