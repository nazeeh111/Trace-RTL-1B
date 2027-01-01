"""A local edit may break the old implementation of an opcode.

Repair *all* operations simultaneously by assigning internal control words.
The operator never changes external instruction bits, port order or default
behavior. Eligibility uses the complete output pair on every operand row,
independently of any feedback or estimate. Only finished transactions can
enter a candidate pool. This experiment is restricted to sealed synthetic
combinational programs, with no configurable external pins.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import prod
from collections import Counter
from pathlib import Path

from two_holes import (Builder,Problem,Solution,check,replay,step,signal,fingerprint)
from specification import axes
from lift_word import raw,sha,generate,sol


def code():
    from closed_tree import code as base
    return sha(Path(__file__).read_bytes()+base().encode())


def problem(row):
    y=tuple(row['y'])
    p=Problem(tuple(row['x']),y,sum(y))
    w=sol(row['cells'][0]['gate']).verify(p)
    n=len(p.inputs)
    q=p.mask.bit_length()
    check(p.exact() and p.mask==(1<<q)-1 and q%4==0 and 4<=n<=8 and
          2<=q//4<=16 and 2<=len(w.gates)<=10 and w.prune(n)==w and
          p.inputs[:2]==(p.mask//15*10,p.mask//15*12),'unsupported root')
    return p,w


def controls(p):
    cols=p.inputs[2:]
    words=[]
    for j in range(0,p.mask.bit_length(),4):
        block=[(x>>j)&15 for x in cols]
        check(all(x in (0,15) for x in block),'invalid state input')
        words.append(sum((x&1)<<k for k,x in enumerate(block)))
    return tuple(words)


def bind(p,words):
    n=len(p.inputs)
    check(len(words)*4==p.mask.bit_length() and all(0<=x<1<<(n-2) for x in words),
          'word domain')
    cols=tuple(sum(((x>>k)&1)<<(4*i) for i,x in enumerate(words))*15 for k in range(n-2))
    return Problem(p.inputs[:2]+cols,p.allowed,p.mask)


def reference(p):
    a,b,c,d=p.allowed
    check(p.exact(),'exact problem only')
    return b|d,c|d


def addresses(bits):
    while bits:
        lo=bits&-bits
        yield (lo.bit_length()-1)//4
        bits^=lo


def allows(rows,words):
    return all((m>>(4*q))&1 for m,q in zip(rows,words,strict=True))


def alone(p,w,op):
    # A single scalar truth-table replay under one control word, used in
    # validation. It does not use the enumerator's substitution identity.
    x=(10,12)+tuple(15*((op>>i)&1) for i in range(len(p.inputs)-2))
    world=Problem(x,(15,15,15,15),15)
    return w.run(world)


def validate(p,w,rows):
    got={}
    for op in range(1<<(len(p.inputs)-2)):
        key=alone(p,w,op)
        got[key]=got.get(key,0)|(1<<(4*op))
    x,y=reference(p)
    expected=tuple(got.get((x>>j&15,y>>j&15),0) for j in range(0,p.mask.bit_length(),4))
    check(expected==rows,'independent recomputation disagrees')


@dataclass(frozen=True)
class Edit:
    gate:int
    term:tuple
    rows:tuple
    stale:int
    program:Solution

    def token(self):return self.gate,self.term

    def variants(self):return prod(v.bit_count() for v in self.rows)

    def repair(self,p,words,strict=False):
        check(allows(self.rows,words),'chosen control is not legal')
        r=bind(p,words)
        check(controls(r)==words and self.program.verify(r).run(r)==reference(p),'bad repair')
        if strict:
            validate(p,self.program,self.rows)
            x,y=self.program.run(p)
            a,b=reference(p)
            check(self.stale==((x^a)|(y^b)).bit_count(),'counterexample count')
        return r


def rewrite(w,n,index,term):
    # Rebuild only the new cone in topological order. A replacement may
    # refer to an independent descendant of a different original gate.
    builder=Builder(n)
    ids={j:2*j for j in range(n)}
    def literal(q):
        return q if q<0 else emit(q>>1)^(q&1)
    def emit(j):
        if j in ids:return ids[j]
        if j==index:
            if len(term)==1:v=literal(term[0])
            else:
                a,b,h,s=term
                v=builder.gate(emit(a),emit(b),h)^s
        else:
            a,b,h=w.gates[j-n]
            v=builder.gate(emit(a),emit(b),h)
        ids[j]=v
        return v
    return builder.finish([literal(z) for z in w.roots])


def replacements(mask,signals,avail):
    yield (-2,),0
    yield (-1,),mask
    for a in avail:
        yield (2*a,),signals[a]
        yield (2*a+1,),signals[a]^mask
    for a,b in combinations(avail,2):
        for k in range(5):
            q=step(a,b,k,signals,mask)
            yield (a,b,k,0),q
            yield (a,b,k,1),q^mask


def edits(p,w,stats=None,strict=False):
    """Every one-site replacement in the specified signed literal or gate grammar.

    Row masks mark valid *complete* control words at bit positions 4*j.
    Distinct syntaxes yielding the same graph after structural hashing are
    merged, preserving the first exact witness and all legal controls.
    """
    n=len(p.inputs)
    if stats is None:stats=Counter()
    mask,pins=axes(n)
    world=Problem(pins,(mask,mask,mask,mask),mask)
    old=controls(p)
    (x,y),state=replay(world,w,{})
    u,v=reference(p)
    step4=mask//15
    targets=[(step4*(u>>j&15),step4*(v>>j&15)) for j in range(0,p.mask.bit_length(),4)]
    # Try targets with the fewest control words first. Every solution
    # reconstructs the original opcode order before returning a witness.
    def hits(a,b,i,j):
        miss=(a^i)|(b^j)
        miss|=miss>>2
        return step4&~(miss|(miss>>1))
    original=tuple(hits(x,y,i,j) for i,j in targets)
    check(allows(original,old),'inconsistent initial word')
    if strict:validate(p,w,original)
    stats.update(roots=1,initial_freedom=prod(t.bit_count() for t in original))
    yield Edit(-1,(),original,0,w)
    order=sorted(range(len(targets)),key=lambda j:original[j].bit_count())
    ordered=[targets[j] for j in order]
    pick=[order.index(j) for j in range(len(targets))]
    reach=[1<<k for k in range(n)]
    for k,(a,b,_) in enumerate(w.gates,n):reach.append((1<<k)|reach[a]|reach[b])
    seen={fingerprint(n,w)}
    for k in range(n,len(state)):
        (a,b),_=replay(world,w,{k:0})
        (c,d),_=replay(world,w,{k:mask})
        cx,cy=a^c,b^d
        check((a^(cx&state[k]),b^(cy&state[k]))==(x,y),'cofactor identity')
        avail=[z for z,g in enumerate(reach) if not (g>>k&1)]
        stats['sites']+=1
        stats['terms']+=2+len(avail)*2+5*len(avail)*(len(avail)-1)
        for term,t in replacements(mask,state,avail):
            xx,yy=a^(cx&t),b^(cy&t)
            rows=[]
            for j,h in ordered:
                block=hits(xx,yy,j,h)
                if not block:break
                rows.append(block)
            else:
                stats['feasible']+=1
                z=rewrite(w,n,k,term)
                tag=fingerprint(n,z)
                if tag in seen:continue
                seen.add(tag)
                bits=tuple(rows[j] for j in pick)
                stale=sum((((xx^x)|(yy^y))>>(4*q)&15).bit_count() for q in old)
                if strict:
                    validate(p,z,bits)
                    check(z.run(world)==(xx,yy) and
                          (stale==0)==allows(bits,old),'bad word transaction')
                stats['distinct']+=1
                stats['rescued' if stale else 'old_valid']+=1
                yield Edit(k,term,bits,stale,z)


@lru_cache(32)
def opcode_basis(count):
    k=(count-1).bit_length()
    table,cols=axes(k)
    return table,cols,tuple(table//((1<<h)+1) for h in (1<<j for j in range(k)))


def pack(words,n):
    full_len=1<<(len(words)-1).bit_length()
    order=tuple(words)+(words[0],)*(full_len-len(words))
    return tuple(sum((v>>j&1)<<i for i,v in enumerate(order)) for j in range(n))


@lru_cache(8192)
def meter(n,col):
    """Opcode truth function complexity for a single internal control."""
    mask,ins,zero=opcode_basis(n)
    m=col if col&1==0 else col^mask
    uses=[((m^(m>>(1<<i)))&z).bit_count() for i,z in enumerate(zero)]
    # Count distinct nonconstant Shannon subproblems (modulo complement).
    curr=[m]
    factors=[]
    for d in range(len(ins)-1,-1,-1):
        selector=1<<d
        half=(1<<selector)-1
        following=[]
        for value in curr:
            a,b=value&half,value>>selector
            following.extend((a,b))
            if a!=b and value not in (half,half<<selector):
                factors.append((d,value^((half|(half<<selector)) if value&1 else 0)))
        curr=following
    return (m,int(m!=0 and m not in ins),sum(bool(x) for x in uses),sum(uses),tuple(factors))


def complexity(n,cols):
    m=set()
    shannon=set()
    support=links=0
    for col in cols:
        norm,active,bits,edges,subs=meter(n,col)
        if active and norm not in m:
            support+=bits
            links+=edges
            shannon.update(subs)
            m.add(norm)
    return (len(m),len(shannon),support,links)


def compact(n,rows,init):
    """Two coordinate sweeps. Each transaction keeps every row feasible."""
    dom=[tuple(addresses(z)) for z in rows]
    if all(len(a)==1 for a in dom):return tuple(a[0] for a in dom)
    words=list(init)
    cols=pack(words,n)
    count=len(rows)
    score=complexity(count,cols)
    for sweep in range(2):
        changed=False
        for i in range(count) if not sweep else reversed(range(count)):
            if len(dom[i])<=1:continue
            old=words[i]
            use=1<<i
            if i==0:use|=opcode_basis(count)[0]^((1<<count)-1)
            best=old
            winning=cols
            for candidate in dom[i]:
                if candidate==old:continue
                nov=tuple(x^(use if (old^candidate)>>j&1 else 0) for j,x in enumerate(cols))
                key=complexity(count,nov)
                if key<score:score,best,winning=key,candidate,nov
            if old!=best:
                changed=True
                words[i],cols=best,winning
        if not changed:break
    check(pack(words,n)==cols and complexity(count,cols)==score,'pin accounting')
    return tuple(words)


@lru_cache(1024)
def words_for(n,rows,old):
    """A deterministic proposal family. No target measurements are used."""
    dom=[tuple(addresses(z)) for z in rows]
    near=tuple(min(values,key=lambda q:((q^r).bit_count(),q)) for values,r in zip(dom,old,strict=True))
    low=tuple(x[0] for x in dom)
    high=tuple(x[-1] for x in dom)
    simple=compact(n,rows,near)
    candidates=[('near',near),('simple',simple),('low',low),('high',high)]
    if len(set((near,low,high)))==3:candidates.append(('sweep',compact(n,rows,low)))
    distinct={}
    for label,words in candidates:distinct.setdefault(words,label)
    return tuple((label,words) for words,label in distinct.items())


def witness(p,e,words,label):
    h=e.repair(p,words)
    return dict(term=e.token(),stale=e.stale,variants=e.variants(),words=words,
                method=label,x=h.inputs,gate=(e.program.gates,e.program.roots))


def scan(a):
    from closed_tree import freeze,cpu,plan,resource
    freeze()
    t=cpu()
    data,h=plan(a.input,a.fold)
    count=Counter()
    detail=[]
    for i,row in enumerate(data[a.start:a.start+a.limit],a.start):
        p,w=problem(row)
        old=controls(p)
        seen=set()
        groups=Counter()
        best=10000
        src=len(w.gates)
        for e in edits(p,w,count,strict=a.audit):
            changes=words_for(len(p.inputs)-2,e.rows,old)
            if e.gate<0:count['modified_root']+=int(len(changes)>1)
            count['proposals']+=len(changes)
            best=min(best,len(e.program.gates))
            for kind,words in changes:
                label='old' if words==old else 'rescued' if e.stale else 'rebind'
                groups[label]+=1
                if a.audit:
                    r=e.repair(p,words,strict=False)
                    check(bind(p,words)==r,'inverse transform')
                if a.emit:
                    r=bind(p,words)
                    g,plan0=generate(r,e.program,4)
                    seen.add(sha(g.binary()))
        count['shorter']+=int(best<src)
        count['unique']+=len(seen)
        detail.append((sum(groups.values()),groups['rescued'],len(seen),src,best))
        if i%32==31 or i==a.start:
            print('census',i,dict(count),round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)
    for j,name in enumerate(('all','rescued','graphs','initial','minimum')):
        values=sorted(r[j] for r in detail)
        print('distribution',name,min(values),values[len(values)//2],max(values),sum(values))
    print('census done',a.fold,a.start,a.limit,h,dict(count),round(cpu()-t,3),flush=True)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('--fold',choices=('fit','dev'),default='fit')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--limit',type=int,default=32)
    ap.add_argument('--emit',action='store_true')
    ap.add_argument('--audit',action='store_true')
    scan(ap.parse_args())
