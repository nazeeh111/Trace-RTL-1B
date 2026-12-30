"""Factor each truth-table response against the free signals of a majority carry.

For each valid orientation of X,Y, find a small set of masks over X,W
where W is Y with a command-controlled sign. A response can use a union
of these masks, optionally complemented, and possibly toggled by carry.
An OR basis may overlap. The X and W projections, generate and kill
are already available or are inputs to the carry. A basis is accepted
only if every opcode is covered. In a logic-only instruction the sign
is also a synthesis variable.

For a fixed X polarity we test all 469 one-, two-, and three-mask sets
from the fourteen nonconstant functions of two inputs. For the most
economical covers, choose command assignments to reuse opcode literals
or existing controls. These degrees of freedom affect the bit logic at
every position. No external mapper calls occur during construction.
"""
from signed_rows import (Signed,Form,command,Orientation,Choice,Dual,Path,require,sha,
    raw,dataclass,Site,Block,Control,Graph,read,restore,base,resolve,mask,bit,lut,
    carries,invert,product,reference,cpu,resource,Counter,argparse,json,time,rtl,
    measure,embedded,methods,combine,probes,Assembly,processor,library,safe_verify,
    torch,outcome,random,replace,attach,tree_of,Field,verify_all,install,companion,
    lru_cache,code as signed)
from itertools import combinations
from functools import reduce
from operator import or_


def code():return sha(Path(__file__).read_bytes()+signed().encode())


@dataclass(frozen=True)
class Basis:
    axis:int=0
    neg:int=0
    algebra:int=1
    drive:int=0
    equal:int=0
    last:int=1
    order:int=0
    pulse:int=0
    combine:int=0


@lru_cache(1)
def bases():
    table=[]
    for n in (1,2,3):
        for b in combinations(range(1,15),n):
            entry=[[] for i in range(16)]
            for s in range(1<<n):
                value=reduce(or_,(b[i] for i in range(n) if bit(s,i)),0)
                entry[value].append((s,0))
                entry[value^15].append((s,1))
            # A majority datapath already provides S=6, D=1, U=8
            # and the two projections 10 and 12 (and complements).
            extra=sum(t in (2,4,11,13) for t in b)
            uses_z=int(bool({6,9}.intersection(b)))
            mass=2*n-1+extra+.32*uses_z
            table.append((mass,b,entry))
    require(len(table)==469,'basis catalogue')
    return sorted(table)


def norm(t,axis,neg,equal):
    o=Orientation(axis,neg)
    q=Form(axis=axis,neg=neg,equal=equal)
    d,_,flip=command(t,q)
    v=invert(t) if d.phase else t
    rows=[]
    for f in ((int(flip),) if t.transition else (0,1)):
        truth=mask(bit(v.emit,o.index(i&1,(i>>1)^f)) for i in range(4))
        rows.append((f,truth))
    return d,(d.enable,tuple(rows))


def expand(item,t):
    enable,options=item
    words=[]
    for flip,truth in options:
        for s,p in t[truth]:
            words.append(flip|(s<<1)|(p<<4)|((p^enable)<<5))
    return tuple(sorted(set(words)))


@lru_cache(512)
def filter_basis(keys):
    accepted=[]
    for cost,b,t in bases():
        choices=[]
        for k in keys:
            options=expand(k,t)
            if not options:break
            choices.append(options)
        else:
            accepted.append((cost,b,tuple(choices)))
    require(accepted,'no transfer factoring')
    return tuple(accepted)


def pins(n):
    return [mask(bit(j,k) for j in range(n)) for k in range(n.bit_length()-1)]


def packed(values):
    return tuple(mask(bit(q,k) for q in values) for k in range(6))


def compress(assignments,slots):
    """Try several deterministic starts, then reduce decoder disagreements.

    Minimize an edge cost on the opcode hypercube. Also give a bonus to
    constants and direct opcode literals. State transitions restrict the
    available set at every vertex before optimization starts.
    """
    num=len(slots)
    op=pins(num)
    full=(1<<num)-1
    special=set(op+[x^full for x in op])
    degree=num.bit_length()-1
    require(1<<degree==num,'opcode table cardinality')
    h=list(range(num))
    edges=[(i,i^(1<<j)) for j in range(degree) for i in h if not bit(i,j)]
    options=[assignments[f] for f in slots]
    weight=(4,3,3,3,2,2)
    count=[sum(w for j,w in enumerate(weight) if bit(i,j)) for i in range(64)]
    def value(labels):
        terms=packed(labels)
        score=sum(count[labels[i]^labels[j]] for i,j in edges)/num
        emit=set()
        for j,t in enumerate(terms):
            if t in (0,full):
                score-=weight[j]*(2. if j<4 else 1.)
                continue
            if t in special or t in emit:score-=.7
            emit.add(t)
            emit.add(full^t)
        return score,terms
    def walk(order):
        initial=[min(row,key=order) for row in options]
        yield value(initial)
        for _ in range(4):
            changed=False
            for i in h:
                if len(options[i])<2:continue
                adj=[initial[i^(1<<k)] for k in range(degree)]
                best=min(options[i],key=lambda v:(sum(count[v^j] for j in adj),order(v)))
                if initial[i]!=best:initial[i]=best;changed=True
            if not changed:break
            yield value(initial)
    starts=(lambda v:(count[v],v),lambda v:(v&1,count[v],v),lambda v:(-(v&1),count[v],v))
    return min(item for key in starts for item in walk(key))


def estimate(b,terms,full,mass):
    nominal=mass
    if terms[0] not in (0,full):nominal+=2.75
    for j,t in enumerate(terms[1:1+len(b)]):
        if t==0:nominal-=1.8
        if t==full:nominal-=.85
    if len(set(terms[4:]))==1:nominal-=1.
    if {0,full}.intersection(terms[4:]):nominal-=.95
    return nominal


@lru_cache(48)
def solve(values,axis,neg,equal):
    ds,demands=zip(*(norm(t,axis,neg,equal) for t in values),strict=True)
    keys=tuple(sorted(set(demands)))
    slots=tuple(keys.index(q) for q in demands)
    eligible=filter_basis(keys)
    full=(1<<len(values))-1
    ranked=[]
    for mass,b,choices in eligible[:36]:
        cost,terms=compress(choices,slots)
        # Padding positions are free and should have no effect.
        price=estimate(b,terms,full,mass)+.025*cost
        ranked.append((price,b,terms))
    ranked.sort()
    return ds,ranked,len(eligible)


def decode(g,t,x,w,d,u,z):
    if t in (0,15):return t//15
    if t in (1,14):return d^int(t!=1)
    if t in (8,7):return u^int(t!=8)
    if t in (10,5):return x^int(t!=10)
    if t in (12,3):return w^int(t!=12)
    if t in (6,9):return z^int(t!=6)
    if t in (2,13):return g.AND(x,w^1)^int(t!=2)
    if t in (4,11):return g.AND(x^1,w)^int(t!=4)
    raise ValueError('mask outside truth table')


@dataclass(frozen=True)
class Factored(Signed):
    terms:tuple
    explored:int

    @classmethod
    def construct(cls,values,choice):
        ds,ranked,n=solve(tuple(values),choice.axis,choice.neg,choice.equal)
        _,b,q=ranked[choice.order%len(ranked)]
        return cls(values,choice,ds,tuple(d.init for d in ds),tuple(d.end for d in ds),
                   tuple((*q[1:4],0,*q[4:])),q[0],b,n)

    def wires(self,ctrl,inputs,tree,extensions=None,feed=None):
        g=ctrl.g
        q=self.choice
        a,b=Orientation(q.axis,q.neg).values(inputs)
        flip=ctrl.lower(self.invert_y)
        w=[g.XOR(v,flip) for v in b]
        kill=[g.AND(x^1,y^1) for x,y in zip(a,w,strict=True)]
        gen=[g.AND(x,y) for x,y in zip(a,w,strict=True)]
        z=[g.AND(d^1,u^1) for d,u in zip(kill,gen,strict=True)]
        if q.algebra==0:p,v=z,a
        elif q.algebra==1:p,v=z if q.drive else [d^1 for d in kill],gen
        elif q.algebra==2:p,v=[t^1 for t in z] if q.drive else gen,[d^1 for d in kill]
        else:raise ValueError('unsupported carry')
        c=carries(g,ctrl.signal(self.initial),p[:-1],v[:-1],tree,q.algebra)
        tables={}
        out=[]
        for j,(x,y,d,u,r,state) in enumerate(zip(a,w,kill,gen,z,c,strict=True)):
            override=extensions.get(j) if extensions else None
            if override not in tables:
                tables[override]=self.table(ctrl,override,out)
            table=tables[override]
            lo,hi=table[-2:]
            controls=table[:len(self.terms)]
            terms=[g.AND(decode(g,t,x,y,d,u,r),s) for t,s in zip(self.terms,controls,strict=True)]
            if feed:
                samples,position=feed
                if position>=0:
                    target=self.terms[position]
                    require((q.axis==0 and target in (5,10)) or (q.axis==1 and target in (3,12)),
                            'bad injection point')
                    sample=(g.XOR(samples[j],flip) if q.axis else samples[j]^q.neg)
                    terms[position]=g.AND(sample^int(target in (3,5)),controls[position])
                elif position==-1:
                    terms.append(samples[j])
            if q.combine==1:terms.reverse()
            h=reduce(g.OR,terms)
            # A scalar is a shared display circuit. A bitwise schedule
            # may precompute both cofactors only where carry is late.
            phase=q.pulse if isinstance(q.pulse,int) else q.pulse[j]
            if phase==0:
                displayed=g.XOR(g.MUX(state,lo,hi),h)
            elif phase==1:
                displayed=g.XOR(g.AND(state,g.XOR(lo,hi)),g.XOR(h,lo))
            elif phase==2:
                displayed=g.MUX(state,g.XOR(h,lo),g.XOR(h,hi))
            else:raise ValueError('pulse')
            if feed and feed[1]==-2:displayed=g.OR(displayed,feed[0][j])
            out.append(displayed)
        if any(t.flag for t in self.values):self.finish(ctrl,inputs,c,z,out)
        return out,p,v,c


def test(a):
    start=cpu()
    rows=read(a.book)['parts']['train']
    proven=0
    count=Counter()
    for i,r in enumerate(rows[:3200]):
        if r['family'] not in ('compare','arith','logic'):continue
        v=restore(r)
        u,ref=reference(v,r['width'])
        for j in range(a.count):
            q=Basis(j%2,j//2%2,j%3,j%2,j//4%2,j//3%3,j//4,j//2%3,j//3%2)
            b=Factored.construct(v,q)
            count[b.terms]+=1
            g=b.graph(r['width'],tree_of(r['width'],('linear','early','bk')[j%3]))
            if len(u.nodes)>240000:u,ref=reference(v,r['width'])
            require(u.load(g)==ref,'factoring changed function')
            proven+=1
        print(i,r['width'],r['family'],b.explored,len(b.terms),proven,round(cpu()-start,2),flush=True)
        if proven>=a.stop*a.count:break
    print(count.most_common(8),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--stop',type=int,default=6)
    p.add_argument('--count',type=int,default=16)
    test(p.parse_args())

