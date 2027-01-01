"""Make an arithmetic result bus double as the fill bits of a moving word.

A conventional shift datapath must distinguish valid source bits from
sign/zero padding. On a non-shift command every lane at that boundary
is instead padded with its own ALU result. The shifter stages downstream
of this boundary execute the identity. Upstream stages are unconstrained
on non-shift commands. This keeps the critical carry path independent of
the upstream distribution and permits moving the join to an internal cut.
"""
from dataclasses import dataclass,replace,asdict
from variants import (Alternative,Site,Choice,Dual,Basis,Factored,Form,Signed,parse,
    package,tree_of,attach,sha,raw,require,verify_all,code as compiler)
from dual_word import (Graph,Control,library,processor,rtl,outcome,measure,methods,
    Assembly,probes,combine,cpu,read,torch,reference,mask,Bypass,Path)
from adaptive_digits import DigitPlan,condense
from adaptive_ring import Ring,route
from adaptive_correlated import Directed
import adaptive_digits,adaptive_ring,adaptive_correlated


def code():
    parts=[Path(k).read_bytes() for k in (__file__,adaptive_digits.__file__,adaptive_ring.__file__,adaptive_correlated.__file__)]
    return sha(b''.join(parts)+compiler().encode())


@dataclass(frozen=True)
class PadFactored(Factored):
    payload:int

    def table(self,ctrl,overrides=None,emitted=None):
        require(overrides is None,'per-lane sign override')
        z=super().table(ctrl)
        for i in (4,5):z[i]=ctrl.g.OR(z[i],self.payload)
        return z


@dataclass(frozen=True)
class PadSigned(Signed):
    payload:int

    def table(self,ctrl,overrides=None,emitted=None):
        require(overrides is None,'per-lane sign override')
        z=super().table(ctrl)
        for i in (4,5):z[i]=ctrl.g.OR(z[i],self.payload)
        return z


@dataclass(frozen=True)
class PadDual(Dual):
    payload:int

    def controls(self,ctrl):
        show,drive=super().controls(ctrl)
        modified=tuple(ctrl.g.OR(z,self.payload) for z in show)
        return modified,modified if show==drive else drive


def padded(block,d,fill):
    positions=mask(bool(x) for x in d.moves)
    if isinstance(block,Signed):
        cls=PadFactored if isinstance(block,Factored) else PadSigned
        packed=tuple(v&~positions for v in block.packed)
        return cls(**{**vars(block),'packed':packed},payload=fill)
    require(isinstance(block,Dual),'unavailable padding decoder')
    ds=tuple(replace(v,display=(0,0),carry=(0,0),enable=0,reverse=0) if m else v
       for v,m in zip(block.demands,d.moves,strict=True))
    return PadDual(**{**vars(block),'demands':ds},payload=fill)


@dataclass(frozen=True)
class Join:
    d:object
    block:object
    tree:object
    mode:int

    def insert(self,g,ctrl,words,net,order):
        require(not order and isinstance(net,Ring),'boundary routing')
        d=self.d
        x,y=words
        w=d.w
        k=d.k
        net.validate(k)
        live=ctrl.signal(d.moves)
        left=ctrl.signal(t and not t.direction for t in d.moves)
        signed=ctrl.signal(t and t.method=='sign' for t in d.moves)
        small=ctrl.signal(t and n for t,n in zip(d.moves,d.narrow,strict=True))
        fill=g.AND(signed,g.MUX(small,x[-1],x[w//2-1]))
        response=padded(self.block,d,fill).wires(ctrl,words,self.tree)[0]
        state=tuple(g.MUX(small,q,fill) if j>=w//2 else q for j,q in enumerate(x))
        amount=tuple(y[:k-1])+(g.AND(y[k-1],small^1),)
        neutral=tuple(g.AND(v,live) for v in amount)
        mode=self.mode
        if mode in (2,3,4):
            # Left-zero and right-zero are aliases. Recode all live zero
            # counts to right-zero. Reserve left-zero to mean all lanes
            # take the alternative response, with net displacement zero.
            if mode==4:
                # The reverse assignment reserves right-zero instead.
                left=g.OR(left,g.AND(live,g.ANY(amount)^1))
                direction=left
            else:
                left=g.AND(left,g.ANY(amount))
                direction=g.OR(live^1,left)
            selector=Control(g,neutral+(direction,))
        else:
            direction=left
            selector=Control(g,(neutral if mode==1 else amount)+(direction,))
        labels=route(net.masks,net.debits,net.cut,net.prefix)
        if mode in (2,3,4):
            pad=tuple(selector.lower(v|(1<<(0 if mode==4 else w))) for v in labels)
        else:
            pad=tuple(g.OR(live^1,selector.lower(v)) for v in labels)
        require(mode in (0,1,2,3,4),'boundary code')
        downstream=tuple(net.selectors(g,neutral,left))
        upstream=tuple(net.selectors(g,amount,left)) if mode in (0,3,4) else downstream
        def boundary(v):
            return tuple(g.MUX(s,a,b) for a,b,s in zip(v,response,pad,strict=True))
        if len(net.masks)==net.cut:state=boundary(state)
        for t in reversed(range(len(net.masks))):
            layer=(downstream if t<net.cut else upstream)[t]
            def switch(i):
                flip=net.polarity
                vs=[]
                for step,on in layer:
                    if net.fuse==1 and t==net.cut:on=g.AND(on,pad[i]^1)
                    vs.append((on,state[(i+step)%w]^flip))
                if net.fuse==1 and t==net.cut:vs.append((pad[i],response[i]^flip))
                u=condense(g,vs,net.order)^flip
                if net.fuse==2 and t==net.cut:
                    return g.OR(g.AND(pad[i]^1,u),g.AND(pad[i],response[i]))
                return u
            state=tuple(switch(i) for i in range(w))
            if t==net.cut and not net.fuse:state=boundary(state)
        return state

    def graph(self,net):
        a,b,c=self.d.axes()
        g=Graph(self.d.m+2*self.d.w)
        ctrl=Control(g,tuple(i*2 for i in c))
        words=tuple(tuple(i*2 for i in row) for row in (a,b))
        g.out=list(self.insert(g,ctrl,words,net,()))
        return g.prune()


def stage(k,kind='binary',cut=None,**extra):
    masks=tuple(1<<i for i in reversed(range(k)))
    p=1
    if kind=='low':masks=masks[::-1]
    elif kind=='pair':masks=masks[:-2]+(3,)
    elif kind=='pairs':masks=tuple((3<<j)&((1<<k)-1) for j in range(0,k,2))[::-1]
    elif kind=='debit':p=0
    elif kind!='binary':raise ValueError('unknown digit template')
    if cut is None:cut=min((k+1)//2,len(masks))
    return Ring(masks,(0,)*len(masks) if p else (0,)*(len(masks)-1)+(-1,),cut,prefix=p,**extra)


def recipe(q,t,flow='ordinary',net=None,mode=0):
    plan=package(q,t)
    if flow=='ordinary':return plan
    plan.update(flow=flow,mode=mode)
    if isinstance(net,str):plan.update(network=net)
    elif isinstance(net,(Ring,DigitPlan)):
        plan.update(network=type(net).__name__,params=asdict(net))
    else:raise ValueError('missing network')
    return plan


def parse_stage(k,plan):
    tag=plan['network']
    if tag not in ('Ring','DigitPlan','Directed'):return dict(methods(k))[tag]
    args=dict(plan['params'])
    for key in ('masks','debits'):args[key]=tuple(args[key])
    return {'Ring':Ring,'DigitPlan':DigitPlan,'Directed':Directed}[tag](**args)


def carry(w,t):
    if isinstance(t,str):return tree_of(w,t)
    require(len(t)==2 and len(t[0])==w-1,'carry program')
    return Bypass(tuple(t[0]),t[1])


class Builder(Alternative):
    def __init__(self,site,lib):
        super().__init__(site,lib,'hybrid')

    def emit(self,plan,**kw):
        if 'flow' not in plan:return super().emit(plan,**kw)
        site=self.site
        d=site.d
        q=parse(plan['cell'])
        tree=carry(site.w,plan['tree'])
        flow=plan['flow']
        block=self.block(q)
        if flow=='pure':
            return attach(site,block,tree)
        require(d and not site.taps,'movement support')
        net=parse_stage(d.k,plan)
        if flow=='join':
            a=Join(d,block,tree,plan['mode'])
            return combine(site.rec,a,net,())[0] if site.rec else a.graph(net)
        require(flow in ('serial','separate'),'unknown assembly')
        if flow=='separate':
            require(isinstance(block,Dual),'parallel grammar')
            block=type(block).construct(d.specification(False),q)
            core=block.graph(site.w,tree)
            a=Assembly(d,core,(),'separate',sha(core.binary()),True)
            order=()
        else:
            core=block.graph(site.w,tree)
            cuts=probes(core,d)
            a=Assembly(d,core,cuts,'joined',sha(core.binary()),False)
            pos=plan['mode']
            require(pos in (-1,0,1),'path')
            which=min(1,len(cuts)-1) if pos==1 else (len(cuts)-1 if pos==-1 else 0)
            order=(which,)*net.depth()
        return combine(site.rec,a,net,order)[0] if site.rec else a.graph(net,order)

    def add(self,plan):
        g=self.emit(plan)
        h=sha(g.binary())
        self.graph[h]=g
        self.plan.setdefault(h,plan)
        if self.queries<3:self.prior.append(h)
        self.history.append((plan,h))
        self.queries+=1
        return h

