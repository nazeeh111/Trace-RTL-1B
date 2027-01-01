"""Total decoder for the recovered binary state-machine interface.

A local instruction supplies two bits of next-state and response data for
each input pair, one per carry value. Pairs compose by function application,
so neither a carry polarity nor an entry in a recovered cell bank is needed.
This fallback is separate from the specialized arithmetic constructors.
"""
from dataclasses import dataclass
from pathlib import Path
from adaptive_joint import Graph,Control,sha,raw,require,parse,stage,recipe,Dual,Choice
from adaptive_program import Builder,code as constructor
from dual_word import mask


def code():return sha(Path(__file__).read_bytes()+constructor().encode())


def columns(ctrl,tables):
    # For a 3-input function, bit x+2*y+4*c denotes its value.
    return tuple(ctrl.lower(mask((q>>j)&1 for q in tables)) for j in range(8))


def lookup(g,table,x,y,axis):
    def mux(a,b,c,d):
        if axis:return g.MUX(x,g.MUX(y,a,c),g.MUX(y,b,d))
        return g.MUX(y,g.MUX(x,a,b),g.MUX(x,c,d))
    return (mux(*table[:4]),mux(*table[4:]))


def states(g,pairs,initial,tree):
    require(tree.n==len(pairs),'carry layout')
    cache={(0,0):(initial,initial)}
    for j,v in enumerate(pairs,1):cache[j,j]=v
    nodes=tree.graph()
    def pair(k):
        if k not in cache:
            lo,hi=nodes[k]
            f=pair(lo)
            a,b=pair(hi)
            cache[k]=tuple(g.MUX(x,a,b) for x in f)
        return cache[k]
    return tuple(pair((0,j))[0] for j in range(len(pairs)+1))


@dataclass(frozen=True)
class Universal:
    values:tuple
    axis:int=0

    def render(self,ctrl,words,tree,policy=None,extra=None):
        g=ctrl.g
        x,y=words
        require(not policy and len(x)==len(y) and x,'Boolean decoder')
        require(all(not v.flag or v.emit==0 for v in self.values),'flag contract')
        init=ctrl.signal(v.origin for v in self.values)
        state=columns(ctrl,tuple(v.transition for v in self.values))
        display=columns(ctrl,tuple(v.emit for v in self.values))
        ends=columns(ctrl,tuple(v.end if v.flag else 0 for v in self.values))
        lines=tuple(lookup(g,state,a,b,self.axis) for a,b in zip(x[:-1],y[:-1],strict=True))
        carries=states(g,lines,init,tree)
        out=[g.MUX(c,*lookup(g,display,a,b,self.axis)) for a,b,c in zip(x,y,carries,strict=True)]
        last=g.MUX(carries[-1],*lookup(g,ends,x[-1],y[-1],self.axis))
        out[0]=g.OR(out[0],last)
        if extra is not None:
            gate=ctrl.choose(extra)
            out=[g.AND(gate,v) for v in out]
        return out

    def graph(self,w,tree):
        m=(len(self.values)-1).bit_length()
        require(len(self.values)==1<<m,'opcode interface')
        g=Graph(m+2*w)
        inputs=tuple(2*(i+1) for i in range(m+2*w))
        ctrl=Control(g,inputs[:m])
        g.out=self.render(ctrl,(inputs[m:m+w],inputs[m+w:]),tree)
        return g.prune()


class OpenBuilder(Builder):
    """Direct constructors, independent of the historical cell bank."""
    def __init__(self,site,force_table=False):
        self.site=site
        self.w=site.w
        self.ordinary={}
        self.queries=0
        self.plan={}
        self.graph={}
        self.history=[]
        self.prior=[]
        self.family='unrestricted'
        self.aux=None
        self.auxiliary='keep'
        self.move='forward'
        self.force_table=force_table
        self.route={}

    def block(self,name):
        if self.force_table:return Universal(self.site.values,name.axis)
        try:return super().block(name)
        except (ValueError,ArithmeticError):
            # The majority basis can reject a transition that is still
            # exactly representable by independent cofactors. Try those
            # before falling back to the unrestricted state-pair decoder.
            for axis in (name.axis,1-name.axis):
                for sign in (name.neg,1-name.neg):
                    q=Choice(axis=axis,neg=sign,algebra=name.algebra,drive=name.drive,
                             equal=name.equal,last=name.last)
                    if q==name:continue
                    try:return Dual.construct(self.site.values,q)
                    except (ValueError,ArithmeticError):pass
            return Universal(self.site.values,name.axis)

    def emit(self,plan,**kw):
        require(plan.get('flow') in ('pure','serial','join','exchange') and not isinstance(plan['cell'],str),
            'unknown program')
        dec=self.block(parse(plan['cell']))
        use=plan
        if isinstance(dec,Universal) and plan.get('flow')=='join':
            use=dict(plan,flow='serial',mode=1)
        if isinstance(dec,Universal) and plan.get('flow')=='exchange':
            use=recipe(parse(plan['cell']),plan['tree'],'serial',stage(self.site.d.k,'debit',fuse=1),1)
        g=super().emit(use,**kw)
        self.route[sha(raw(plan))]=(type(dec).__name__,use['flow'])
        return g

