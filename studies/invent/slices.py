"""Recognize functional subrelations inside wider combinational modules.

Use only the partition into port widths. No operand or opcode names,
one-hot restrictions, impossible modes or shift-range assumptions. Test
all control valuations, and check BDD equality for every detected mode.
"""
from infer import (module,Compiler,Graph,Universe,Cofactors,Mode,Rule,dataclass,raw,
                   require,json,Path,sha,Counter,detect,evaluate,vars_,members,
                   cpu,time,write,argparse,code as parse,itertools)
from matrix import outputs
from wordcuts import ancestors
import math,gc,resource


def code():return sha(Path(__file__).read_bytes()+parse().encode())


def ports(mod,direction):
    start=int(direction=='input')
    for p in mod['ports'].values():
        if p['direction']!=direction:continue
        length=len(p['bits'])
        yield tuple(range(start,start+length))
        start+=length


def clone(source,target,roots,pins=None):
    if pins is None:
        require(target.n==source.n,'input count')
        pins=[i*2 for i in range(source.n+1)]
    active=ancestors(source,roots)
    table={i:v for i,v in enumerate(pins)}
    def tr(v):return table[v>>1]^(v&1)
    for i in sorted(active):
        if i<=source.n:continue
        a,b=source.gates[i]
        table[i]=target.AND(tr(a),tr(b))
    return tuple(tr(x) for x in roots)


@dataclass(frozen=True,slots=True)
class Coordinates:
    result:tuple
    operands:tuple
    ctrl:tuple
    extra:tuple

    def order(self,leading=0):
        signals=list(self.ctrl)
        for x in self.operands:signals.extend(x[:leading])
        for ts in zip(*self.operands,strict=True):signals.extend(t for t in ts if t not in signals)
        return tuple(signals)+self.extra


def groups(mod,g,limit=11):
    for y in ports(mod,'output'):
        if not 8<=len(y)<=128:continue
        used=ancestors(g,[g.out[i] for i in y])
        data=tuple(x for x in ports(mod,'input') if len(x)==len(y) and used.intersection(x))
        if not 2<=len(data)<=4:continue
        other=set(range(1,g.n+1)).difference(*data)
        controls=tuple(sorted(used&other))
        if len(controls)>limit:continue
        yield Coordinates(y,data,controls,tuple(sorted(other-used)))


def shift(v,a,direction,method):
    w=len(a)
    if direction==1:
        pad=(a[-1],)*v if method=='sign' else a[:v] if method=='rotate' else (0,)*v
        return a[v:]+pad
    pad=a[w-v:] if method=='rotate' else (0,)*v
    return pad+a[:w-v]


@dataclass(frozen=True,slots=True)
class Move:
    source:int
    count:int
    direction:int
    method:str


def barrel(cof,signals,data,enabled):
    if len(enabled)!=2:return
    for i,j in itertools.permutations(enabled):
        source=data[i]
        w=len(source)
        if w&(w-1):continue
        indices=data[j][:(w-1).bit_length()]
        initial=tuple(cof.u.pins[k] for k in source)
        if cof.select(signals,indices,0)!=initial:continue
        for direction,kind in [(0,'zero'),(1,'zero'),(1,'sign'),(0,'rotate'),(1,'rotate')]:
            if all(cof.select(signals,indices,z)==shift(z,initial,direction,kind) for z in range(1,w)):
                return Move(i,j,direction,kind)


@dataclass(frozen=True,slots=True)
class Branch:
    data:tuple
    modes:tuple
    move:Move|None
    active:tuple

    def kind(self):
        if self.move:return 'barrel'
        if not self.modes:return 'unknown'
        t=self.modes[0]
        if t.rule.flag:return 'flag'
        if t.rule.transition:return 'state'
        return 'logic' if t.gate==1 else 'predicated'


def analyze(cof,signals,operands,limit=4):
    u=cof.u
    needed=0
    for s in signals:needed|=u.dep[s>>1]
    active=tuple(i for i,row in enumerate(operands) if any(needed>>cof.rank[v]&1 for v in row))
    if len(active)<=2:
        choice=tuple(sorted([*active,*[i for i in range(len(operands)) if i not in active][:2-len(active)]]))
        a,b=map(operands.__getitem__,choice)
        options=detect(cof,signals,a,b,limit)
        accepted=[]
        for x in options:
            try:outputs(x.rule)
            except ValueError:continue
            require(evaluate(u,x,a,b)==signals,'mode check')
            accepted.append(x)
        if accepted:return Branch(choice,tuple(accepted),None,active)
        m=barrel(cof,signals,operands,active)
        if m:return Branch((),(),m,active)
    return Branch((),(),None,active)


class Word:
    def __init__(self,g,c,cap=450000,leading=0):
        self.g=g
        self.c=c
        self.u=u=Universe(c.order(leading),cap=cap)
        cof=Cofactors(u)
        self.values=clone(g,u,[g.out[i] for i in c.result],u.pins)
        seen={}
        self.rows=[]
        self.targets=[]
        for i in range(1<<len(c.ctrl)):
            v=cof.select(self.values,c.ctrl,i)
            if v not in seen:seen[v]=analyze(cof,v,c.operands)
            self.rows.append(seen[v])
            self.targets.append(v)
        self.size=len(u.nodes)
        self.distinct=len(seen)

    def stats(self):
        return dict(width=len(self.c.result),controls=len(self.c.ctrl),words=len(self.c.operands),
                    unique=self.distinct,total=len(self.rows),nodes=self.size,
                    kinds=Counter(q.kind() for q in self.rows))


def sources(a):
    data=json.loads((a.inputs/'cases.json').read_bytes())
    for item in data:
        if item['id'] not in a.only:continue
        src=(a.inputs/item['file']).read_bytes()
        require(sha(src)==item['sha256'],'input change')
        yield item['id'],src


def explore(a):
    for name,src in sources(a):
        t=cpu()
        try:
            top,mod=module(src)
            g=Compiler(mod).run()
            print(name,g.score(),g.n,len(g.out),flush=True)
            for c in groups(mod,g):
                for leading in sorted(set(a.leading)):
                    try:
                        w=Word(g,c,a.cap,leading)
                        print(name,leading,w.stats(),round(cpu()-t,3),flush=True)
                        if a.verbose:
                            used=set()
                            for idx,(sig,b) in enumerate(zip(w.targets,w.rows,strict=True)):
                                if sig in used:continue
                                used.add(sig)
                                print(idx,b.kind(),b.active,b.move or
                                      [(t.shift,t.reverse,*vars_(t.rule),t.gate) for t in b.modes],flush=True)
                        del w
                        break
                    except ValueError as exc:
                        print(name,leading,'rejected',str(exc)[:128],flush=True)
                    finally:gc.collect()
        except (KeyError,ValueError,OverflowError) as exc:
            print(name,'unsupported',type(exc).__name__,str(exc)[:60],flush=True)
        print('cost',name,cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--leading',nargs='+',type=int,default=[0,5])
    p.add_argument('--cap',type=int,default=450000)
    p.add_argument('--verbose',action='store_true')
    explore(p.parse_args())
