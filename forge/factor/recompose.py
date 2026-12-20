"""Share exact multi-output covers across Boolean cones.

The optional cover pass computes an irredundant cover of small supports
by recursive cofactors. The second pass chooses shared subproducts across
all demands at once. Rewriting never changes the set of primary inputs.
"""
from divide import bits,ROOT
from incidence import score_moves
from functools import lru_cache
from collections import Counter,defaultdict
from heapq import heapify,heappush,heappop
from itertools import combinations
from pathlib import Path
import sys
sys.path.append(str(ROOT/'agent'))
from graph import Graph

def cover(pins,mask,target,order):
    """Minato's recursive ISOP with a freely chosen Shannon order.

    Every recursive call has a lower and upper truth set; assert the
    invariant again when concretizing the selected cover.
    """
    @lru_cache(None)
    def visit(level,lo,hi):
        if not lo:return (),0
        if hi==mask:return ((),),mask
        if lo&~hi or level>=len(order):raise ArithmeticError('cofactor range')
        i=order[level]
        bit=pins[i][1];s=1<<i
        l0=lo&~bit;l0|=l0<<s
        h0=hi&~bit;h0|=h0<<s
        l1=lo&bit;l1|=l1>>s
        h1=hi&bit;h1|=h1>>s
        if l0==l1 and h0==h1:return visit(level+1,l0,h0)
        neg,zero=visit(level+1,l0&~h1,h0)
        pos,one=visit(level+1,l1&~h0,h1)
        free,other=visit(level+1,(l0&~zero)|(l1&~one),h0&h1)
        v=pins[i][0]
        result=tuple(row+(v^1,) for row in neg)+tuple(row+(v,) for row in pos)+free
        truth=(zero&~bit)|(one&bit)|other
        if lo&~truth or truth&~hi:raise ArithmeticError('cover care')
        return result,truth
    try:
        cubes,value=visit(0,target,target)
        if value!=target:raise ArithmeticError('cover disagreement')
        return cubes
    finally:visit.cache_clear()

def concrete(g,domains,terms,mask):
    # Independent truth reconstruction before touching the full circuit.
    tt=dict(domains)
    result=0
    ys=[]
    for row in terms:
        v=mask
        for z in row:v&=tt[z&~1]^(mask if z&1 else 0)
        result|=v
        ys.append(g.ALL(row))
    return g.ANY(ys),result

def expose(src,*,variables=10,reverse=False,cap=28):
    if not 3<=variables<=12:raise ValueError('cover dimension')
    g=Graph(src.n)
    select={}
    # Find outputs of the region with tractable support, bounded by
    # either a primary output or a gate needing a wider support.
    small={k for k in range(src.n+1,len(src.gates)) if
           (s:=src.support(k*2)) is not None and len(s)<=variables}
    border={z//2 for z in src.out}
    for k,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
        if k not in small:border.update([a//2,b//2])
    stats=Counter()
    for k in sorted(border&small):
        mask,pins,output=src.tables([k*2])
        truth=output[0]
        if len(pins)<3:continue
        stats.update(tries=1)
        old=set()
        todo=[k]
        while todo and len(old)<120:
            i=todo.pop()
            if i in old or i<=src.n:continue
            old.add(i)
            todo.extend(a//2 for a in src.gates[i])
        def rank(i):
            step=1<<i
            influence=((truth^(truth>>step))&~pins[i][1]).bit_count()
            return (-influence if not reverse else influence,i)
        order=sorted(range(len(pins)),key=rank)
        plans=[]
        if stats['tries']>600:break
        for s in (0,1):
            terms=cover(pins,mask,truth^(mask if s else 0),order)
            size=sum(map(len,terms))
            if len(terms)>cap or size>min(112,2*len(old)+4):continue
            plans.append((size+.35*len(terms),s,terms))
        if not plans:continue
        _,sign,terms=min(plans)
        res,val=concrete(g,pins,terms,mask)
        if val^(mask if sign else 0)!=truth:raise ArithmeticError('cover changed a function')
        select[k]=res^sign
        stats.update(exposed=1,old=len(old),cubes=len(terms))
    ids=[2*k for k in range(src.n+1)]
    def tr(x):return ids[x//2]^(x&1)
    for k,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
        ids.append(select[k] if k in select else g.AND(tr(a),tr(b)))
    g.out=list(map(tr,src.out))
    return g.prune(),stats

def flatten(src,cap):
    """Keep inverted edges as boundaries and flatten positive products."""
    groups={}
    for i,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
        flat=set()
        for z in (a,b):
            j=z//2
            if j<=src.n or z&1 or len(groups[j])+len(flat)>=cap:
                flat.add(z)
            else:flat.update(groups[j])
        groups[i]=flat
    # A cap may have added a boundary inside an already absorbed cone.
    active=set()
    stack=[v//2 for v in src.out]
    while stack:
        i=stack.pop()
        if i<=src.n or i in active:continue
        active.add(i)
        stack.extend(z//2 for z in groups[i])
    return {i:groups[i] for i in sorted(active)}

def incidences(groups):
    # Restrict actions to pairs observed in a product, linear in the
    # number of demands for bounded width. Group by connected component.
    entries=defaultdict(int)
    pairs=Counter()
    for i,row in enumerate(groups.values()):
        for a in row:entries[a]|=1<<i
        pairs.update(combinations(sorted(row),2))
    edges=[(a,b,entries[a]&entries[b]) for (a,b),n in pairs.items() if n>=2]
    return entries,edges

def rank(entries,actions,policy,largest=48):
    if policy in ('greedy','equal'):
        return [part.bit_count()-1+(.15*((entries[a]==part)+(entries[b]==part)) if policy=='equal' else 0.)
                for a,b,part in actions]
    # Bound memory on large graphs. Each shard scores as many adjacent
    # candidates as possible and may include extra competing signals.
    by_row=defaultdict(list)
    for a,col in entries.items():
        if col.bit_count()>1:
            for j in bits(col):by_row[j].append(a)
    values=[]
    for offset in range(0,len(actions),largest//2):
        piece=actions[offset:offset+largest//2]
        columns=sorted({k for a,b,p in piece for k in (a,b)})
        peers=Counter()
        for a,b,p in piece:
            for j in bits(p):peers.update(by_row[j])
        for k in columns:peers.pop(k,None)
        columns.extend(v for v,n in sorted(peers.items(),key=lambda x:(-x[1],x[0]))[:largest-len(columns)])
        positions={a:i for i,a in enumerate(columns)}
        local=[(positions[a],positions[b],p) for a,b,p in piece]
        state=tuple(entries[z] for z in columns)
        if policy=='lookahead':
            values+=score_moves(state,local,policy)
        else:
            # Message passing also sees opportunities just outside
            # the selected set. Include only real intersections.
            own=set((i,j) for i,j,p in local)
            pool=list(local)
            for i,j in combinations(range(len(state)),2):
                if (i,j) in own:continue
                p=state[i]&state[j]
                if p.bit_count()>=2:pool.append((i,j,p))
            values+=score_moves(state,pool,policy)[:len(local)]
    return values

def build(g,terms):
    work=[(g.level[k//2],k) for k in set(terms)]
    heapify(work)
    while len(work)>1:
        a=heappop(work)[1];b=heappop(work)[1]
        v=g.AND(a,b)
        heappush(work,(g.level[v//2],v))
    return work[0][1] if work else 1

def compose(src,policy,*,cap=12,turns=12,allowance=3072):
    if not 4<=cap<=20 or not 1<=turns<=24:raise ValueError('factoring bounds')
    groups=flatten(src,cap)
    if len(groups)>18000:raise ValueError('graph limit')
    keys=list(groups)
    pairs={}
    stats=Counter(products=len(keys),roots=len(src.out),input_nodes=src.score()[0])
    for step in range(turns):
        entries,choices=incidences(groups)
        if not choices or stats['scored']>=allowance:break
        choices=sorted(choices,key=lambda t:(-t[2].bit_count(),t[0],t[1]))[:allowance-stats['scored']]
        value=rank(entries,choices,policy)
        used=set()
        for ix in sorted(range(len(choices)),key=lambda i:(-value[i],i)):
            a,b,part=choices[ix]
            if a in used or b in used:continue
            used.update((a,b))
            nxt=2*(len(src.gates)+len(pairs))
            pairs[nxt//2]=[a,b]
            for j in bits(part):
                row=groups[keys[j]]
                row.remove(a);row.remove(b);row.add(nxt)
            stats.update(selected=1,nominal=part.bit_count()-1)
        stats.update(scored=len(choices),rounds=1)
    groups.update(pairs)
    g=Graph(src.n)
    ids={j:2*j for j in range(src.n+1)}
    underway=set()
    def emit(v):
        i=v//2
        if i not in ids:
            if i in underway:raise ArithmeticError('cyclic factor')
            underway.add(i)
            ids[i]=build(g,[emit(z) for z in sorted(groups[i])])
            underway.remove(i)
        return ids[i]^(v&1)
    g.out=list(map(emit,src.out))
    out=g.prune()
    stats.update(output_nodes=out.score()[0])
    return out,stats

def synthesize(src,policy,*,cover_mode=0,variables=10,cap=12,turns=12):
    if cover_mode not in (0,1,2):raise ValueError('cover mode')
    stats=Counter()
    if cover_mode:src,stats=expose(src,variables=variables,reverse=(cover_mode==2))
    h,changes=compose(src,policy,cap=cap,turns=turns)
    return h,dict(stats+changes)
