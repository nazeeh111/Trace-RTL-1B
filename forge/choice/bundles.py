"""Match library cells across derivations of the same Boolean function.

A cut may use a freshly synthesized AND at the root and children from
different implementations. Every internal vertex is a signed, proved
class. Require truth-table equality over *all* assignments to cut leaves,
even those excluded by unreachable combinations in the containing design.
The selected gates are re-emitted as technology-independent Boolean RTL.
"""
from unify import Graph,ROOT
from extract import available
from collections import defaultdict,Counter,deque
from functools import lru_cache
from typing import NamedTuple
import itertools,sys,math
for k in ('phase','credit','agent','recover'):
    if str(ROOT/k) not in sys.path:sys.path.append(str(ROOT/k))
from virtual import classes,cell,areas

class Choice(NamedTuple):
    name:str
    pins:tuple
    area:float
    neural:float
    levels:float
    decoded:int
    combines:int

@lru_cache(None)
def library():
    lookup=defaultdict(dict)
    for name,n,kind,cost in classes():
        for order in itertools.permutations(range(n)):
            for bits in range(1<<n):
                pins=tuple((i<<1)|((bits>>i)&1) for i in order)
                g=Graph(n)
                out=cell(g,name,[v+2 for v in pins])
                _,_,truth=g.tables([out])
                impl=lookup[n,truth[0]]
                # Preserve pin order of the matching primitive, including
                # the data polarities and the select pin of a multiplexer.
                entry=(cost*.001,name,pins,(1.,1.,1.,1.2,1.5)[min(4,n-1)] if kind<5 else 2.)
                impl[bits]=min(impl.get(bits,entry),entry)
    return {k:tuple(sorted(v.values())) for k,v in lookup.items()}

@lru_cache(4)
def axes(n):
    return tuple(sum(((v>>k)&1)<<v for v in range(1<<n)) for k in range(n))

def cut_truth(ops,leaves):
    width=len(leaves)
    mask=(1<<(1<<width))-1
    values=dict(zip(leaves,axes(width),strict=True))
    def lit(x):return values[x>>1]^(mask if x&1 else 0)
    for j,(a,b,p) in reversed(ops):
        if j in values:raise ArithmeticError('cut cycle')
        values[j]=(lit(a)&lit(b))^(mask if p else 0)
    return values[ops[0][0]],mask

def patterns(j,indices,cap,depth=5):
    # Enumerate bounded acyclic replacements in deterministic breadth-first
    # order. Expanding one class replaces all its uses in the cut together.
    work=deque()
    for key in indices[j]:
        work.append((((j,key),),frozenset(x>>1 for x in key[:2])))
    seen=set()
    while work and len(seen)<cap:
        path,leaves=work.popleft()
        key=tuple(sorted(path))
        if key in seen:continue
        seen.add(key)
        yield path,tuple(sorted(leaves))
        if len(path)>=depth or len(work)>cap*2:continue
        inner={u for u,k in path}
        for u in sorted(leaves):
            if u not in indices:continue
            for k in indices[u][:4]:
                a,b=k[0]>>1,k[1]>>1
                if a in inner or b in inner or u in (a,b):continue
                row=(leaves-{u})|{a,b}
                if 2<=len(row)<=4:work.append((path+((u,k),),row))

def generate(pool,new=None,cap=40):
    if not 4<=cap<=128:raise ValueError('cut count')
    nodes=available(pool)
    if not nodes or len(nodes)>14000:return {},{},{}
    table=library()
    def rank(j,k):
        v=pool.candidates[j][k]
        return (v[0]/v[2],-v[2],k)
    indices={j:sorted(pool.candidates[j],key=lambda k:rank(j,k)) for j in nodes}
    counters=Counter()
    menu={}
    learned=new or set()
    for j in nodes:
        choices=[{},{}]
        for path,leaves in patterns(j,indices,cap):
            counters['examined']+=1
            bits,mask=cut_truth(path,leaves)
            ports=len(leaves)
            for phase in range(2):
                matches=table.get((ports,bits^(mask if phase else 0)))
                if not matches:continue
                attrs=[pool.candidates[u][k] for u,k in path]
                predicted=sum(e[0]/e[2] for e in attrs)
                introduced=sum(obj in learned for obj in path)
                # A nonempty intersection means one initial graph already
                # contained every implementation in this local derivation.
                mixed=int(not set.intersection(*(e[3] for e in attrs)))
                counters['matched']+=1
                for cost,name,pins,levels in matches:
                    args=tuple(2*leaves[i>>1]+(i&1) for i in pins)
                    option=Choice(name,args,cost,max(0.,predicted),levels,introduced,mixed)
                    label=tuple(sorted(args))
                    group=choices[phase]
                    if label not in group or option.area+option.neural<group[label].area+group[label].neural:
                        group[label]=option
        for b,group in enumerate(choices):
            if not group:raise ArithmeticError('missing binary realization')
            menu[2*j+b]=tuple(sorted(group.values()))
            counters.update(available=len(group),decoded=sum(int(v.decoded>0) for v in group.values()),
                            mixed=sum(v.combines for v in group.values()))
    return menu,nodes,dict(counters)

def inverter(x):
    unit=areas()['INV_X1']
    return Choice('INV_X1',(x^1,),unit,unit,.45,0,0)

def closure(roots,choices,allowed):
    """Resolve cycles by trying lower-ranked alternatives, then drop dead nodes."""
    done={}
    pending=set()
    def dfs(x):
        if x in allowed or x in done:return True
        if x in pending:return False
        pending.add(x)
        for pick in choices[x]:
            if all(dfs(y) for y in pick.pins):
                done[x]=pick
                pending.remove(x)
                return True
        pending.remove(x)
        return False
    if not all(map(dfs,roots)):raise ArithmeticError('missing acyclic cover')
    used=Counter(roots)
    reachable={}
    for x,v in reversed(done.items()):
        if used[x]:
            reachable[x]=v;used.update(v.pins)
    return dict(reversed(reachable.items())),used

def realize(pool,selected):
    g=Graph(pool.n)
    values={0:0,1:1,**{2*k:2*k for k in range(1,pool.n+1)}}
    for target,v in selected.items():
        values[target]=cell(g,v.name,[values[k] for k in v.pins])
    g.out=[values[x] for x in pool.out]
    return g.prune()

def fee(choice,mix):
    # The action charge is already in area units. Limit excursions on
    # unseen cell structures, particularly around duplicated inversions.
    unit=choice.area
    return (1.-mix)*unit+mix*min(2.5*unit,max(.25*unit,choice.neural))

def plan(pool,menu,nodes,mix,penalty,rounds=4):
    if not 0<=mix<=1 or not 0<=penalty<=2 or not 1<=rounds<=8:raise ValueError('objective')
    free={0,1,*range(2,pool.n*2+2,2)}
    refs=Counter(pool.out)
    for j in nodes:
        a,b,p=next(iter(pool.candidates[j]))
        refs.update((a,b))
    inputs={j:[inverter(j)] for j in range(3,2*pool.n+2,2)}
    scores={j:(0.,0.) for j in free}
    ranks=defaultdict(list)
    for j,r in inputs.items():
        scores[j]=r[0].area/max(1,refs[j]),r[0].levels
        ranks[j]=r
    curves=[]
    best=math.inf
    winning=None
    for turn in range(rounds):
        for j in nodes:
            even=2*j
            options={}
            for k in (even,even+1):
                good=[]
                for v in menu[k]:
                    if not all(x in scores for x in v.pins):continue
                    a=fee(v,mix)+sum(scores[x][0] for x in v.pins)
                    h=v.levels+max(scores[x][1] for x in v.pins)
                    good.append((a+penalty*h,a,h,v))
                good.sort()
                options[k]=good
            for k in (even,even+1):
                if options[k^1]:
                    _,a,h,v=options[k^1][0]
                    inv=inverter(k);h+=inv.levels
                    a=a/max(1.,refs[k^1])+inv.area
                    # Direct cells always remain available for both signs.
                    options[k].append((a+penalty*h,a,h,inv))
            for k in (even,even+1):
                order=sorted(options[k])
                if not order:raise ArithmeticError('unresolved phase')
                _,a,h,_=order[0]
                scores[k]=a/max(1.,refs[k]),h
                ranks[k]=[v[3] for v in order]
        used,current=closure(pool.out,ranks,free)
        depths={k:0. for k in free}
        for k,v in used.items():depths[k]=v.levels+max(depths[i] for i in v.pins)
        depth=max(depths[o] for o in pool.out)
        objective=sum(fee(v,mix) for v in used.values())+penalty*depth
        curves.append(round(objective,6))
        if objective<best:best=objective;winning=used
        for x in scores:refs[x]=.32*refs[x]+.68*max(1,current[x])
    stats=Counter(v.name for v in winning.values())
    record=dict(cells=len(winning),by_cell=dict(stats),mix=mix,penalty=penalty,curve=curves,
                mixed=sum(v.combines for v in winning.values()),
                decoded=sum(bool(v.decoded) for v in winning.values()),
                inverter=sum(v.name=='INV_X1' for v in winning.values()),
                nominal=sum(v.area for v in winning.values()))
    return realize(pool,winning),record

def expand(pool,new=None,cap=40,neural=True):
    menu,nodes,info=generate(pool,new,cap)
    if not menu:return [],info
    variants=[]
    for mix,penalty in ([(0.,.065),(.42,.08),(.74,.22)] if neural else
                        [(0.,.065),(0.,.012),(0.,.22)]):
        graph,choice=plan(pool,menu,nodes,mix,penalty)
        variants.append((graph,choice))
    return variants,info
