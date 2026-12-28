"""Infer repeated one-bit recurrences from a combinational relation.

Only port widths are used to propose a coordinate system. Enumerate
every control valuation, even those that a processor might never issue.
Residual equality is exact under the chosen input order. A failed
decomposition never authorizes removing the corresponding behavior.
"""
from pathlib import Path
import sys,json,itertools,math,time,argparse,tempfile
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'lanes'))
from compact import members,module,Compiler,code as base,write,cpu,require,raw,sha
from partition import Universe,Graph,Counter,dataclass
from functools import lru_cache
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+base().encode())


def coordinates(mod):
    groups=[]
    start=1
    for p in mod['ports'].values():
        if p['direction']!='input':continue
        n=len(p['bits'])
        groups.append(tuple(range(start,start+n)))
        start+=n
    outs=[]
    start=0
    for p in mod['ports'].values():
        if p['direction']!='output':continue
        n=len(p['bits'])
        outs.append(tuple(range(start,start+n)))
        start+=n
    for a,b in itertools.combinations(groups,2):
        if len(a)!=len(b) or len(a)<4:continue
        c=tuple(x for g in groups if g!=a and g!=b for x in g)
        if not 0<len(c)<=9:continue
        for y in outs:
            if len(y)==len(a):yield a,b,c,y


def linear(a,b,ctrl):
    return ctrl+tuple(itertools.chain.from_iterable(zip(a,b,strict=True)))


class Cofactors:
    def __init__(self,u):
        self.u=u
        self.rank={k:i for i,k in enumerate(u.order)}
        @lru_cache(100000)
        def at(t,v,b):
            if not (u.dep[t>>1]>>v&1):return t
            i,l,h=u.split(t)
            if i==v:return h if b else l
            return u.node(i,at(l,v,b),at(h,v,b))
        self.at=at

    def select(self,signals,columns,z):
        def cut(t):
            for j,k in enumerate(columns):
                if k:t=self.at(t,self.rank[k],z>>j&1)
            return t
        return tuple(cut(t) for t in signals)


@dataclass(frozen=True,slots=True)
class Step:
    width:int
    arity:int
    # Entries = pre-state, local valuation, output, next-state.
    table:tuple


def sequence(cof,out,a,b,flag):
    """Identify the minimal residual at each word boundary."""
    # For a scalar result, its whole function remains in the residual
    # tuple until the end, even when low input bits have been consumed.
    states=[out if not flag else (out[0],)]
    events=[]
    for i,(p,q) in enumerate(zip(a,b,strict=True)):
        forward={}
        table=[]
        for j,bundle in enumerate(states):
            for k in range(4):
                if not p and k&1 or not q and k&2:continue
                rem=cof.select(bundle,(p,q),k)
                final=i+1==len(a)
                if flag:
                    bit=rem[0] if final else 0
                    if final:rem=()
                else:bit,rem=rem[0],rem[1:]
                if bit>1:return
                n=forward.setdefault(rem,len(forward))
                table.append((j,k,bit,n))
        if len(forward)>2:return
        events.append(Step(len(states),len(forward),tuple(table)))
        states=list(forward)
    return tuple(events)


def pack(values):
    return sum((v if v>=0 else 0)<<i for i,v in enumerate(values))


def join(table,i,value):
    if table[i]==-1:table[i]=value
    return table[i]==value


@dataclass(frozen=True,slots=True)
class Rule:
    origin:int
    emit:int
    transition:int
    flag:int
    end:int


def recur(events,flag):
    """Merge partially observed rows by trying every phase of a state.

    No transition is required after the last output. On a comparison
    the most significant bit can have a different final readout. No
    unobserved valuation becomes an external assumption.
    """
    blank=(-1,)*8
    states={(i,i,blank,blank) for i in range(2)}
    for j,e in enumerate(events):
        final=j+1==len(events)
        nxt=set()
        for origin,pre,emit,tr in states:
            for phase in range(1 if final else 2):
                x=list(emit)
                y=list(tr)
                end=[-1]*8
                for state,k,v,future in e.table:
                    index=k|((state^pre)<<2)
                    if flag:
                        if final and not join(end,index,v):break
                    elif not join(x,index,v):break
                    if not final and not join(y,index,future^phase):break
                else:
                    if final:
                        yield Rule(origin,pack(x),pack(y),int(flag),pack(end))
                    else:nxt.add((origin,phase,tuple(x),tuple(y)))
        if not nxt or len(nxt)>512:return
        states=nxt


@dataclass(frozen=True,slots=True)
class Mode:
    shift:int
    reverse:bool
    rule:Rule
    gate:int=1


def align(a,k):return (0,)*k+a[:len(a)-k]


def elementary(cof,targets,a,b):
    """A shared condition can qualify all bits, with no mutual exclusion."""
    for vector,truth in [(a,10),(b,12)]:
        predicate=cof.select((targets[0],),(vector[0],),1)[0]
        if predicate==0:continue
        if all(cof.u.AND(predicate,cof.u.pins[k])==v for k,v in zip(vector,targets,strict=True)):
            return Mode(0,False,Rule(0,truth*17,0,0,0),predicate)


def simple(cof,targets,a,b):
    bits=[-1]*4
    for t,p,q in zip(targets,a,b,strict=True):
        for i in range(4):
            if not p and i&1 or not q and i&2:continue
            z=cof.select((t,),(p,q),i)[0]
            if z>1 or not join(bits,i,z):return
    return pack(bits)


def detect(cof,signals,a,b,max_shift):
    flag=not any(signals[1:]) and signals[0]!=0
    for s in range(min(max_shift+1,len(a))):
        for rev in range(1 if not s else 2):
            p,q=(a,align(b,s)) if rev else (align(a,s),b)
            bit=simple(cof,signals,p,q)
            if bit is not None:
                return (Mode(s,bool(rev),Rule(0,bit*17,0,0,0)),)
            trial=sequence(cof,signals,p,q,flag)
            if trial:
                options=set(recur(trial,flag))
                if options:
                    return tuple(Mode(s,bool(rev),r) for r in sorted(options,key=lambda x:tuple(vars_(x))))
    gate=elementary(cof,signals,a,b)
    return (gate,) if gate else ()


def vars_(v):return (v.origin,v.emit,v.transition,v.flag,v.end)


def lut(u,t,inputs):
    if not inputs:return t&1
    k=1<<(len(inputs)-1)
    mask=(1<<k)-1
    return u.MUX(inputs[-1],lut(u,t&mask,inputs[:-1]),lut(u,t>>k,inputs[:-1]))


def evaluate(u,mode,a,b):
    r=mode.rule
    p,q=(a,align(b,mode.shift)) if mode.reverse else (align(a,mode.shift),b)
    c=r.origin
    out=[]
    for i,j in zip(p,q,strict=True):
        args=(u.pins[i],u.pins[j],c)
        v=lut(u,r.emit,args)
        out.append(u.AND(mode.gate,v))
        c=lut(u,r.transition,args)
    if r.flag:out[0]=lut(u,r.end,args)
    return tuple(out)


class Problem:
    def __init__(self,src,width=5,cap=400000):
        self.top,self.mod=module(src)
        self.comp=Compiler(self.mod)
        self.g=self.comp.run()
        axes=next(coordinates(self.mod),None)
        require(axes is not None,'port shapes')
        self.a,self.b,self.ctrl,self.y=axes
        self.u=u=Universe(linear(self.a,self.b,self.ctrl),cap=cap)
        self.outputs=u.load(self.g)
        self.bundle=tuple(self.outputs[i] for i in self.y)
        cof=Cofactors(u)
        self.mode=[]
        self.cases=[]
        memo={}
        for k in range(1<<len(self.ctrl)):
            target=cof.select(self.bundle,self.ctrl,k)
            if target not in memo:
                options=detect(cof,target,self.a,self.b,width)
                for value in options:
                    require(evaluate(u,value,self.a,self.b)==target,'failed recurrence')
                memo[target]=options
            self.mode.append(memo[target])
            self.cases.append(target)
        self.distinct=len(memo)

    def describe(self):
        return dict(width=len(self.y),controls=len(self.ctrl),outputs=len(self.outputs),
              origin=sha(self.g.binary()),score=self.g.score(),distinct=self.distinct,nodes=len(self.u.nodes),
              accepted=sum(bool(t) for t in self.mode),total=len(self.mode),
              cases=[[[x.shift,int(x.reverse),*vars_(x.rule),x.gate] for x in row] for row in self.mode])


def profile(a):
    a.out.mkdir(exist_ok=True,parents=True)
    for name,src in members(a):
        t=cpu()
        record=dict(sha=sha(src),name=name,code=code(),width=a.width,cap=a.cap)
        try:
            p=Problem(src,a.width,a.cap)
            s=p.describe()
            record.update(summary=s)
            print(name,s['score'],s['distinct'],s['accepted'],s['total'],s['nodes'],
                  round(cpu()-t,3),flush=True)
            if a.verbose:
                seen=set()
                for j,z in enumerate(s['cases']):
                    if not z:print('unsupported',j);continue
                    key=raw(z)
                    if key not in seen:print(j,len(z),z[:6],flush=True)
                    seen.add(key)
        except (RecursionError,ValueError,KeyError) as exc:
            if str(exc)=='failed recurrence':raise
            record['error']=str(exc)[:80]
            print('skip',name,record['error'],flush=True)
        record.update(cpu=cpu()-t)
        write(a.out/(name+'.json'),record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--field',action='store_true')
    p.add_argument('--only',nargs='*',default=[])
    p.add_argument('--verbose',action='store_true')
    for k,v in dict(width=5,cap=400000,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    profile(p.parse_args())
