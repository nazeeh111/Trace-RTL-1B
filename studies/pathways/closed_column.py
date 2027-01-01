"""Program and truth-column features for constructive decoder learning.

Only one complete output pair is legal at each external assignment.
Internal controls may have different meanings after the edit. Input
features cannot access mapped labels or the original proposal scores.
"""
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
import math
import closed_assignment as assignment
import closed_quotient as mapping
import closed_rebind as rb
from closed_rebind import (Problem,check,Builder,axes,replay,controls,raw,sha)
from specification import Graph

G,Q,C=28,28,28
COST=.266
MAX=6


def code():
    return sha(Path(__file__).read_bytes()+Path(assignment.__file__).read_bytes()+
               (mapping.code()+rb.code()).encode())


def static(graph,weight):
    check(len(weight)==len(graph.gates),'bad weight')
    roots=list(dict.fromkeys(q for q in graph.out if q>1))
    if not roots:return 0
    return mapping.cover(graph.n,graph.gates,weight,roots)[0]


def price(program,bits):
    """Price a free control implementation before binding its shared decoder."""
    g=Graph(bits+2)
    g.out=list(program.emit(g,[2*i for i in range(1,g.n+1)]))
    g=g.prune()
    weights=[0,4,4]+[1]*bits
    for x,y in g.gates[g.n+1:]:weights.append(max(weights[x>>1],weights[y>>1]))
    return static(g,weights)


def simplify(program,n,pin,const):
    """Measure topological changes after fixing one free control."""
    builder=Builder(n)
    ids=[2*i for i in range(n)]
    ids[pin]=-2^const
    for a,b,k in program.gates:ids.append(builder.gate(ids[a],ids[b],k))
    return builder.finish([q if q<0 else ids[q>>1]^(q&1) for q in program.roots])


@lru_cache(16384)
def decoder(count,mask):
    """Features of the whole pin truth function, with all default rows."""
    k=(count-1).bit_length()
    length=1<<k
    full,ins,lows=rb.opcode_basis(count)
    check(2<=count<=16 and 0<=mask<(1<<count),'bad truth column')
    mask|=(full^((1<<count)-1)) if mask&1 else 0
    norm,active,support,links,terms=rb.meter(count,mask)
    if not active:bill=int(bool(mask&1 and norm))*2
    else:
        g=Graph(k)
        nodes=[mask>>j&1 for j in range(length)]
        for j in range(k):
            nodes=[g.MUX(2*(j+1),a,b) for a,b in zip(nodes[::2],nodes[1::2],strict=True)]
        g.out=nodes
        g=g.prune()
        bill=static(g,[0]+[1]*(len(g.gates)-1))
    def influence(h):return ((mask^(mask>>(1<<h)))&lows[h]).bit_count()*2/length
    activity=[influence(j) for j in range(k)]
    bias=mask.bit_count()/length
    nearest=min((mask^x).bit_count() for t in ins for x in (t,full^t))/length
    symmetry=min((mask^x).bit_count() for x in (0,full))/length
    segments=(mask^(mask>>1)).bit_count()/length
    phases=[(mask^x).bit_count()/length for x in ins]
    parity=0
    for x in ins:parity^=x
    gray=(parity^mask).bit_count()/length
    return (bill/16,1.,float(active),float(norm==0),float(mask==0),float(mask==full),
            bias,symmetry,nearest,support/4,links/32,len(terms)/14,len(set(terms))/14,
            segments,sum(activity)/k,min(activity),max(activity),min(phases),max(phases),
            min(gray,1-gray),float(mask&1),float(mask in ins),float((full^mask) in ins),k/4)


@dataclass(frozen=True)
class Frame:
    device:tuple
    pins:tuple
    old:tuple
    fixed:tuple
    rows:tuple

    def column(self,pin,x):
        m=len(self.rows)
        q=self.old[pin]
        lo,hi=self.fixed[pin]
        optional=hi^lo
        p=decoder(m,x)
        result=p+((x^q).bit_count()/m,(x&q).bit_count()/m,
                  (optional&x).bit_count()/m,(optional&(x^q)).bit_count()/m)
        check(len(result)==C,'column dimension')
        return result

    def encode(self,words):
        cols=assignment.columns(words,len(self.pins))
        check(rb.allows(self.rows,words),'illegal code')
        return tuple(self.column(b,x) for b,x in enumerate(cols))


def program(p,e):
    n=len(p.inputs)
    bits=n-2
    m=len(e.rows)
    check(1<=bits<=MAX and 2<=m<=16,'unsupported program')
    mask,ins=axes(n)
    world=Problem(ins,(mask,)*4,mask)
    w=e.program
    (a,b),trace=replay(world,w,{})
    uses=[[] for _ in trace]
    depth=[0]*n
    distance=[0]*len(trace)
    extent=[1<<k for k in range(n)]
    def frac(q):return q.bit_count()/(1<<n)
    for i,(x,y,k) in enumerate(w.gates,n):
        depth.append(1+max(depth[x],depth[y]))
        extent.append(extent[x]|extent[y])
        uses[x].append((i,k==4,k&1))
        uses[y].append((i,k==4,k>>1&1))
    for i in range(len(trace)-1,n-1,-1):
        for q in w.gates[i-n][:2]:distance[q]=max(distance[q],distance[i]+1)
    def output(r):return extent[r>>1] if r>=0 else 0
    out1,out2=map(output,w.roots)
    count=len(w.gates)
    free=[t.bit_count() for t in e.rows]
    expected=rb.reference(p)
    current=w.run(p)
    misses=[((x^y).bit_count()/(4*m)) for x,y in zip(current,expected,strict=True)]
    basic=(price(w,bits)/160,1.,bits/6,m/16,count/16,w.charge()/180,
           sum(k==4 for _,_,k in w.gates)/10,sum((k&1)+(k>>1&1) for _,_,k in w.gates)/20,
           max(depth)/16,sum(len(u)>1 for u in uses)/12,max(map(len,uses))/8,
           sum(z<0 for z in w.roots)/2,sum(v&1 for v in w.roots)/2,
           (out1|out2).bit_count()/8,(out1&out2).bit_count()/8,
           sum(bool(z&3) for z in extent[n:])/12)
    semantic=(float(e.stale>0),e.stale/(4*m),*misses,frac(a),frac(b),frac(a&b),frac(a^b),
              sum(t==1 for t in free)/m,max(free)/(1<<bits),sum(free)/(m<<bits),
              sum(math.log2(t) for t in free)/(m*bits))
    device=basic+semantic
    old=assignment.columns(controls(p),bits)
    planes=assignment.planes(bits)
    pin_rows=[]
    fixed=[]
    for pin in range(2,n):
        b0=pin-2
        user=uses[pin]
        descendants=[j for j,c in enumerate(extent[n:],n) if c>>pin&1]
        t0=simplify(w,n,pin,0)
        t1=simplify(w,n,pin,1)
        structural=(1.,len(user)/8,sum(x for _,x,_ in user)/6,sum(v for _,_,v in user)/6,
                    distance[pin]/16,len(descendants)/16,
                    sum(bool(extent[j]&3) for j in descendants)/12,
                    float(out1>>pin&1),float(out2>>pin&1),
                    (count-len(t0.gates))/12,(count-len(t1.gates))/12,
                    (w.charge()-t0.charge())/160,(w.charge()-t1.charge())/160,
                    sum(r==2*pin for r in w.roots)/2,sum(r==2*pin+1 for r in w.roots)/2,
                    float(not user))
        lo,hi=assignment.bounds(e.rows,planes[b0])
        fixed.append((lo,hi))
        step0=1<<pin
        l=mask//((1<<step0)+1)
        x=(a^(a>>step0))&l
        y=(b^(b>>step0))&l
        z=x|y
        options=lo^hi
        observed=old[b0]
        functional=(frac(x)*2,frac(y)*2,frac(x&y)*2,frac(z)*2,
                    frac(z&ins[0])*4,frac(z&ins[1])*4,
                    frac(a&ins[pin])*2,frac(b&ins[pin])*2,
                    lo.bit_count()/m,options.bit_count()/m,observed.bit_count()/m,
                    (((observed^lo)&~options).bit_count())/m)
        pin_rows.append(structural+functional)
    check(len(device)==G and all(len(v)==Q for v in pin_rows),'pin dimension')
    return Frame(device,tuple(pin_rows),old,tuple(fixed),e.rows)
