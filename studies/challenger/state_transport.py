"""Move command-dependent logic phases into the carry state at selected bits.

Pure Boolean instructions do not use arithmetic carry. At protected
positions force their state to a command-dependent constant. This lets
the output use the same state input for both logic and arithmetic, even
when some logic truth tables were complemented. A change to an arithmetic
or comparison transition is forbidden. The graph builder is separate from
the frozen inference adapter.
"""
from dual_word import (Path,sha,raw,require,Orientation,Choice,Dual,replace,carries,dataclass,
    cpu,Site,read,library,argparse,bit,mask)
from cohort import Field,tree_of,recipes
from itertools import product
import random


def code():return sha(Path(__file__).read_bytes())


def update(g,algebra,p,v,high,low,reset):
    """Pass or restore a known state. On active operations both masks are zero."""
    if algebra==0:
        if reset:return g.AND(p,g.OR(high,low)^1),g.OR(high,g.AND(v,low^1))
        return g.OR(p,g.OR(high,low)),v
    if algebra==1:
        if reset:return g.AND(p,low^1),g.OR(high,g.AND(v,low^1))
        return g.OR(p,high),g.AND(v,low^1)
    if algebra==2:
        if reset:return g.OR(p,high),g.AND(low^1,g.OR(high,v))
        return g.AND(p,low^1),g.OR(v,high)
    raise ValueError('carry law')


def witness():
    """Exhaust all transition encodings, including reset and no-op cases."""
    class Logic:
        AND=staticmethod(lambda x,y:x&y)
        OR=staticmethod(lambda x,y:x|y)
    apply=(lambda p,v,c:c if p else v,
           lambda p,v,c:v|(p&c),lambda p,v,c:v&(p|c))
    for k in range(3):
        for hi,lo,reset in product((0,1),repeat=3):
            if hi and lo:continue
            for p,v,c in product((0,1),repeat=3):
                if (hi or lo) and not reset and c!=hi:continue
                a,b=update(Logic,k,p,v,hi,lo,reset)
                expected=hi if (hi or lo) else apply[k](p,v,c)
                require(apply[k](a,b,c)==expected,'transport law')
        # At a maintained position, a zero state is preserved by disabling
        # generate, and a one state by disabling kill. These constraints can
        # move *before* the operand logic into two shared command tables.
        for c,x,l,h,drive in product((0,1),repeat=5):
            d=(1-x)&(1-l)&(1-c)
            u=x&(1-h)&c
            z=1-(d|u)
            p,v=((z,x),(z if drive else 1-d,u),(1-z if drive else u,1-d))[k]
            require(apply[k](p,v,c)==c,'command-level hold')


def orientation(ds):
    phases={d.reverse for d in ds if d.enable}
    require(len(phases)<=1,'mixed readout')
    return next(iter(phases),0)


def states(values,q):
    """Possible logic-only states. Favor unmodified cofactors at a fixed point."""
    ds=Dual.construct(values,q).demands
    phase=orientation(ds)
    rows=[]
    for t,d in zip(values,ds,strict=True):
        if t.transition or t.flag:
            rows.append((0,0,0))
            continue
        initial=phase^d.reverse
        def changes(c):
            desired=d.display[1-c]^(3 if c!=initial else 0)
            return (3^desired).bit_count(),c!=initial
        rows.append((1,initial,min((0,1),key=changes)))
    return tuple(mask(x) for x in zip(*rows,strict=True))


@dataclass(frozen=True)
class Transport(Dual):
    protected:int
    fused:int

    @classmethod
    def construct(cls,values,choice,protected,fused,commands=None):
        base=Dual.construct(values,choice)
        if commands is not None:
            phase=orientation(base.demands)
            rows=[]
            for i,(t,d) in enumerate(zip(values,base.demands,strict=True)):
                if not (t.transition or t.flag):
                    rev=bit(commands,i)^phase
                    if rev!=d.reverse:
                        flip=tuple(v^3 for v in d.display)
                        d=replace(d,carry=flip,display=flip,reverse=rev)
                rows.append(d)
            base=replace(base,demands=tuple(rows))
        return cls(base.values,choice,base.demands,base.initial,base.terminal,protected,fused)

    def wires(self,ctrl,inputs,tree,extensions=None):
        require(not extensions,'synthetic operator only')
        q=self.choice
        g=ctrl.g
        xs,ys=Orientation(q.axis,q.neg).values(inputs)
        show,drive=self.controls(ctrl)
        phase=orientation(self.demands)
        sign=[d.reverse^phase for d in self.demands]
        logic=[not t.transition and not t.flag for t in self.values]
        # A controller can request a real transition while displaying a
        # state-independent result. Never overwrite that transition.
        separate=ctrl.signal(bool(t.transition and not t.flag and not d.enable)
                   for t,d in zip(self.values,self.demands,strict=True))
        pairs=list(zip(logic,sign,strict=True))
        high=ctrl.signal(a and b for a,b in pairs)
        low=ctrl.signal(a and not b for a,b in pairs)
        first=ctrl.signal(b if a and self.protected&3 else s for (a,b),s in zip(pairs,self.initial,strict=True))
        gate=ctrl.signal(not t.flag for t in self.values)
        enabled=ctrl.signal(d.enable for d in self.demands)
        inv=ctrl.signal(d.reverse and not d.enable for d in self.demands)
        p,v,z=[],[],[]
        hold=lambda j:(self.protected>>j)&1
        constrained=drive
        if self.fused&4:
            constrained=self.choose_masks(ctrl,[
                (3 if a and b else d.carry[0],3 if a and not b else d.carry[1])
                for (a,b),d in zip(pairs,self.demands,strict=True)])
        for j,(x,y) in enumerate(zip(xs,ys,strict=True)):
            reset=hold(j+1) and not (hold(j) or j==0)
            cmd=constrained if hold(j+1) and not reset else drive
            d,u,r=self.logic(g,x,y,cmd)
            if q.algebra==0:a,b=r,x
            elif q.algebra==1:a,b=(r if q.drive else d^1),u
            elif q.algebra==2:a,b=(r^1 if q.drive else u),d^1
            else:raise ValueError('carry law')
            if hold(j+1) and (reset or not self.fused&4):
                a,b=update(g,q.algebra,a,b,high,low,reset)
            p.append(a)
            v.append(b)
            z.append(r if show==cmd else self.logic(g,x,y,show)[2])
        state=carries(g,first,p[:-1],v[:-1],tree,q.algebra)
        out=[]
        for i,(r,c) in enumerate(zip(z,state,strict=True)):
            term=c^phase
            if hold(i) and separate:term=g.MUX(separate,term,inv)
            if not hold(i):
                if self.fused&1:term=g.OR(inv,g.AND(enabled,term))
                else:term=g.MUX(enabled,inv,term)
            if not hold(i) and q.polarity:
                val=g.XOR(g.AND(gate,r),term)
            else:
                if self.fused&2:bit=g.AND(g.OR(r,term),g.AND(r,term)^1)
                else:bit=g.XOR(r,term)
                val=g.AND(gate,bit)
            out.append(val)
        if any(t.flag for t in self.values):self.finish(ctrl,inputs,state,z,out)
        return out,p,v,state


class Builder(Field):
    def emit(self,plan,**kw):
        if 'protected' not in plan:return super().emit(plan,**kw)
        require(not self.site.rec and not self.site.d,'synthetic only')
        mask=plan['protected']
        require(0<=mask<(1<<self.w),'mask outside word')
        q=Choice(*plan['cell'])
        block=Transport.construct(self.site.values,q,mask,plan['fused'],plan.get('commands'))
        return block.graph(self.w,tree_of(self.w,plan['tree']))

    def put(self,plan):
        g=self.emit(plan)
        h=sha(g.binary())
        self.plan.setdefault(h,plan)
        self.graph[h]=g
        if self.queries<3:self.prior.append(h)
        self.history.append((plan,h))
        self.queries+=1
        return h


def tests(a):
    witness()
    rows=read(a.bank)['parts']['train']
    lib=library()
    total=0
    t=cpu()
    for i,row in enumerate(rows[:a.limit]):
        f=Builder(Site.synthetic(row),lib)
        rng=random.Random(row['digest'])
        for j in range(48):
            q=Choice(j//3%2,j//6%2,j%3,j//12%2,j%2,j%3,j%4,j//4%2,j//8%6)
            n=f.w
            testmask=[(1<<n)-1,((1<<(n//2))-1)<<(n//2),0,rng.randrange(1<<n)][j//3%4]
            logic,current,closest=states(f.site.values,q)
            assignment=rng.choice([None,current,closest,0,logic,rng.randrange(1<<len(f.site.values))&logic])
            f.put(dict(cell=q.key(),tree=('linear','early','bk','published')[j%4],
                      protected=testmask,fused=rng.randrange(8),commands=assignment))
        verdicts=dict(f.check(list(f.graph)))
        require(verdicts.keys()==f.graph.keys() and all(verdicts.values()),'graph proofs')
        total+=len(verdicts)
        print(i,row['family'],row['width'],len(verdicts),total,round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('--limit',type=int,default=6)
    tests(p.parse_args())

