"""Synthesize circuits that support a set of binary truth functions.

A leaf 'p' is an independent scalar programming input. A subexpression
has a *set* of possible two-variable Boolean functions, one function per
pin assignment. Distinct subtrees have independent pins. Composition is
therefore the Cartesian image, even when the two variables are correlated.
The library is a teacher and a classical control, not a constraint on what
a learned circuit may emit.
"""
from itertools import product
from collections import Counter,defaultdict
from functools import lru_cache
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json
import time

OPS='&^?'
FEE=(3,6,7)
ARITY=(2,2,3)
LEAVES='xy01p'
MAXPINS=6


def require(c,reason):
    if not c:raise ValueError(reason)


def raw(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def sha(x):return sha256(x).hexdigest()
def code():return sha(Path(__file__).read_bytes())


@lru_cache(65536)
def elements(n):return tuple(i for i in range(n.bit_length()) if n>>i&1)


def functions(x):return sum(1<<t for t in set(x))


def operate(k,a,b,c=0):
    if k==0:return a&b
    if k==1:return a^b
    if k==2:return a&c|~a&b
    raise ValueError('unknown gate')


@lru_cache(131072)
def compose(k,*masks):
    return functions(operate(k,*row) for row in product(*(elements(i) for i in masks)))


@lru_cache(65536)
def complement(n):return functions(15-i for i in elements(n))


def negate(s):return s[1:] if s.startswith('~') else '~'+s


def parse(s):
    # Linear prefix code. Every use of a programming leaf is fresh.
    def sub(i):
        require(i<len(s),'unexpected end')
        c=s[i]
        i+=1
        if c in LEAVES:return i,c
        require(c in '~&^?','unknown opcode')
        children=[]
        for _ in range(1 if c=='~' else ARITY[OPS.index(c)]):
            i,e=sub(i)
            children.append(e)
        return i,(c,*children)
    i,x=sub(0)
    require(i==len(s),'trailing operands')
    return x


def interpret(s,x,y,pins,full):
    # Independent execution for reference checks and lowering tests.
    p=iter(pins)
    def visit(e):
        if e=='p':return next(p)
        if type(e) is str:return dict(x=x,y=y)[e] if e in 'xy' else int(e)*full
        op,*children=e
        if op=='~':return full^visit(children[0])
        return operate(OPS.index(op),*map(visit,children))
    value=visit(parse(s))
    require(next(p,None) is None,'unused pins')
    return value


def evaluate(s):
    return functions(interpret(s,10,12,settings,15) for settings in product((0,15),repeat=s.count('p')))


@dataclass(frozen=True,slots=True,order=True)
class Macro:
    price:int
    pins:int
    depth:int
    form:str
    cover:int

    def dump(self):return (self.price,self.pins,self.depth,self.form,self.cover)


def cuts(n,k):
    if k==1:
        yield n,
        return
    for a in range(n+1):
        for other in cuts(n-a,k-1):yield (a,*other)


def minimal(present,seen):
    # A strictly larger language at no more cost, depth and pins
    # dominates for coverage, but may use different decoder hardware.
    approved=[]
    for f in sorted(present.values(),key=lambda r:(r.pins,r.depth,-r.cover.bit_count(),r.form)):
        if any(a.pins<=f.pins and a.depth<=f.depth and a.cover&f.cover==f.cover
               for a in seen):continue
        approved.append(f)
        seen.append(f)
    return approved


def generate(budget=18,pins=5,verbose=False):
    by=defaultdict(list)
    total=[]
    t=time.process_time()
    for cost in range(budget+1):
        options={}
        def add(key,fee,h,p,word):
            r=Macro(fee,p,h,word,key)
            index=(key,p)
            if index not in options or r<options[index]:options[index]=r
        if cost==0:
            for s in ('0','1','p','x','~x','y','~y'):add(evaluate(s),0,0,s.count('p'),s)
        for k,fee in enumerate(FEE):
            if fee>cost:continue
            for split in cuts(cost-fee,ARITY[k]):
                if k!=2 and split[0]>split[1]:continue
                if not all(by[i] for i in split):continue
                for terms in product(*(by[i] for i in split)):
                    if k!=2 and terms[0]>terms[1]:continue
                    p=sum(c.pins for c in terms)
                    if p>pins:continue
                    mask=compose(k,*(c.cover for c in terms))
                    h=(1 if k==0 else 2)+max(c.depth for c in terms)
                    expr=OPS[k]+''.join(c.form for c in terms)
                    add(mask,cost,h,p,expr)
                    add(complement(mask),cost,h,p,negate(expr))
        by[cost]=minimal(options,total)
        if verbose and options:print(cost,len(options),len(by[cost]),len(total),round(time.process_time()-t,3),flush=True)
    return tuple(sorted(total))


def load(path):
    m=json.loads(path.read_bytes())
    require(m['code']==code(),'library code')
    rows=[Macro(*d) for d in m['rows']]
    require(rows and sorted(set(rows))==rows and all(r.pins==r.form.count('p') and
         r.cover==evaluate(r.form) and r.price==sum(i*int(r.form.count(o)) for i,o in zip(FEE,OPS))
         for r in rows),'bad library')
    return rows


def main(a):
    require(0<=a.budget<=32 and 0<=a.pins<=MAXPINS,'budget')
    rows=generate(a.budget,a.pins,True)
    data=dict(code=code(),budget=a.budget,pins=a.pins,rows=[x.dump() for x in rows])
    a.path.write_bytes(raw(data)+b'\n')
    require(rows==tuple(load(a.path)),'inconsistent export')
    print('library',sha(a.path.read_bytes()),len(rows),max(r.cover.bit_count() for r in rows),
          sorted(Counter(r.cover.bit_count() for r in rows).items()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--budget',type=int,default=21)
    p.add_argument('--pins',type=int,default=5)
    main(p.parse_args())
