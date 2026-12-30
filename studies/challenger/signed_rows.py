"""Use one of the four operand rows as a free response phase.

With X and W chosen so the carry is majority(X,W,C), every displayed
bit for a fixed opcode is a two-input truth table plus an optional C.
Choose one table row as an origin. Distribute that row to two command
wires, one for each C. Now at most three operand minterms are needed
to flip the selected command. Two are already the generate and kill
terms of the carry. This works even if a different operation must
remain alive solely for flag generation.

The class below also supports injecting an extension value into the
command wires. All graph variants still require an independent check.
"""
from dual_word import (Orientation,Choice,Dual,Path,require,sha,raw,dataclass,
    Site,Block,Control,Graph,read,restore,base,resolve,mask,bit,lut,carries,
    invert,product,reference,cpu,resource,Counter,argparse,json,time,rtl,measure,
    embedded,methods,combine,probes,Assembly,processor,library,safe_verify,
    torch,outcome,random,replace,code as previous)
from cohort import attach,tree_of,Field
from slices import groups,Universe,clone
from additional_bus import cec
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+previous().encode())


@dataclass(frozen=True)
class Form:
    axis:int=0
    neg:int=0
    algebra:int=1
    drive:int=0
    equal:int=0
    last:int=1
    origin:int=1
    implementation:int=0
    logic:int=0


@lru_cache(20000)
def command(t,q):
    o=Orientation(q.axis,q.neg)
    d=resolve(t,o,q.equal,0)
    if d.equality is not None:
        flip=q.neg^q.equal^1
    elif t.transition:
        require(d.carry in ((2,1),(1,2)),'non-majority transfer')
        flip=d.carry[0]==1
    else:
        flip=(0,1,bit(t.emit,0)^bit(t.emit,3),q.neg)[q.logic]
    values=invert(t) if d.phase else t
    f=values.emit&15
    index=tuple(o.index(i&1,(i>>1)^flip) for i in range(4))
    row=tuple(bit(f,k) for k in index)
    origin=row[q.origin]
    diff=tuple(v^origin for v in row)
    pulse=origin,origin^d.enable
    require(not diff[q.origin],'missing origin')
    for i,k in enumerate(index):
        for c in (0,1):
            if values.transition and d.equality is None:
                require(int((i==3) or (i!=0 and c))==bit(values.transition,4*c+k),'carry law')
            if d.equality is not None:
                expect=int(i in (1,2))^q.equal
                require(expect==int(k in (0,3)),'equality')
            require((diff[i]^pulse[c])==bit(values.emit,4*c+k),'display law')
    return d,tuple((*diff,*pulse)),int(flip)


@dataclass(frozen=True)
class Signed(Dual):
    packed:tuple
    invert_y:int

    @classmethod
    def construct(cls,values,choice):
        row,cycles,signs=zip(*(command(t,choice) for t in values),strict=True)
        commands=tuple(map(mask,zip(*cycles,strict=True)))
        return cls(values,choice,row,tuple(t.init for t in row),tuple(t.end for t in row),
                   commands,mask(signs))

    def table(self,ctrl,overrides=None,emitted=None):
        g=ctrl.g
        fill=0
        if overrides is None:
            keep=(1<<len(self.values))-1
        else:
            keep=mask(k is None for k in overrides)
            fill=ctrl.choose(0 if k is None or k<0 else emitted[k] for k in overrides)
        values=[ctrl.lower(t&keep) for t in self.packed]
        values[4:]=[g.OR(v,fill) for v in values[4:]]
        return values

    def wires(self,ctrl,inputs,tree,extensions=None):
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
        previous={}
        out=[]
        for j,(x,y,d,u,r,state) in enumerate(zip(a,w,kill,gen,z,c,strict=True)):
            override=extensions.get(j) if extensions else None
            if override not in previous:
                previous[override]=self.table(ctrl,override,out)
            s0,s1,s2,s3,t0,t1=previous[override]
            trigger=g.MUX(state,t0,t1)
            if q.implementation==0:
                # Two diagonal terms can absorb the same carry gates.
                m=g.OR(g.AND(d,s0),g.AND(u,s3))
                v1=g.AND(g.AND(x,y^1),s1)
                v2=g.AND(g.AND(x^1,y),s2)
                ans=g.XOR(trigger,g.OR(m,g.OR(v1,v2)))
            elif q.implementation==1:
                equal=g.OR(g.AND(d,s0),g.AND(u,s3))
                middle=g.AND(r,g.MUX(x,s2,s1))
                ans=g.XOR(trigger,g.OR(equal,middle))
            elif q.implementation==2:
                by_x=g.MUX(r,g.MUX(x,s0,s3),g.MUX(x,s2,s1))
                ans=g.XOR(trigger,by_x)
            elif q.implementation==3:
                between=g.OR(g.AND(g.AND(x,u^1),s1),g.AND(g.AND(x^1,d^1),s2))
                table=g.OR(g.OR(g.AND(d,s0),g.AND(u,s3)),between)
                ans=g.XOR(trigger,table)
            else:raise ValueError('implementation')
            out.append(ans)
        if any(t.flag for t in self.values):self.finish(ctrl,inputs,c,z,out)
        return out,p,v,c


def companion(site):
    """Find an unrelated full-width A+B by its Boolean function alone."""
    s=site.rec.subject
    c=s.primary.word.c
    for coord in groups(s.mod,s.g):
        if set(c.result).intersection(coord.result) or coord.ctrl or len(coord.operands)!=2:continue
        left,right=coord.operands
        if not set(left+right)<=set(c.extra):continue
        u=Universe(coord.order(),cap=160000)
        try:
            outputs=clone(s.g,u,[s.g.out[i] for i in coord.result],u.pins)
            expect=[]
            carry=0
            for j,k in zip(left,right,strict=True):
                x,y=u.pins[j],u.pins[k]
                expect.append(lut(u,150,(x,y,carry)))
                carry=lut(u,232,(x,y,carry))
            if outputs==tuple(expect):return coord
        except ValueError as e:
            if str(e)!='decision node cap':raise
    return None


def install(g,plan,style):
    if not plan or style=='keep':return g
    a,b=([2*i for i in word] for word in plan.operands)
    n=len(a)
    tree=tree_of(n,style)
    m=Graph(g.n)
    old=[i for i in range(len(g.out)) if i not in plan.result]
    m.out=[None]*len(g.out)
    copied=clone(g,m,[g.out[i] for i in old])
    for i,y in zip(old,copied,strict=True):m.out[i]=y
    q=[m.XOR(x,y) for x,y in zip(a,b,strict=True)]
    p=[m.OR(x,y) for x,y in zip(a,b,strict=True)]
    v=[m.AND(x,y) for x,y in zip(a,b,strict=True)]
    cc=carries(m,0,p[:-1],v[:-1],tree,1)
    for i,z,c in zip(plan.result,q,cc,strict=True):m.out[i]=m.XOR(z,c)
    require(all(v is not None for v in m.out),'incomplete module')
    return m.prune()


def verify_all(site,g,secondary):
    if not secondary:return safe_verify(site.rec.subject,g)
    h=sha(g.binary())
    rec=cec(site.rec.subject.g,{h:g})[h]
    require(rec['checked']=='proved','whole module proof')
    return dict(abc=h,reference=sha(site.rec.subject.g.binary()))


def cases(limit):
    for j,(a,k,m,t) in enumerate(product((0,1),(1,2,0),(0,1,3),('early','linear','bk'))):
        if j>=limit:break
        yield Form(axis=a,algebra=k,implementation=m,last=j%3,origin=1 if (j//3)%2 else 2),t


def test(a):
    rows=read(a.book)['parts']['train']
    start=cpu()
    total=0
    for i in range(a.start,a.stop):
        row=rows[i]
        v=restore(row)
        w=row['width']
        u,ref=reference(v,w)
        for j in range(a.count):
            q=Form(j%2,(j//2)%2,j%3,j%2,(j//4)%2,(j//3)%3,(j//2)%4,(j//4)%4,j%4)
            b=Signed.construct(v,q)
            g=b.graph(w,tree_of(w,('linear','early','bk')[j%3]))
            if len(u.nodes)>240000:u,ref=reference(v,w)
            require(u.load(g)==ref,'signed recurrence')
            total+=1
        print(i,w,row['family'],total,round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    for k,v in dict(count=32,start=0,stop=4).items():p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())

