"""Apply signed cofactor ordering to observed boundary functions in a DAG."""
from axis_model import search
from cofactors import ROOT,axes,construct
from collections import Counter,defaultdict
import hashlib,sys
sys.path.append(str(ROOT/'agent'))
from graph import Graph

def boundary(src,capacity,stages):
    """A boundary gives each selected intermediate a driver in the
    preceding layer or a primary pin. Group across cones after finding
    these cuts, so every combination has a legal implementation."""
    depths=[0]*(src.n+1)
    pins={i:frozenset([i]) for i in range(1,src.n+1)}
    pins[0]=frozenset()
    roots=set(z//2 for z in src.out)
    level=defaultdict(list)
    for k,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
        i,j=a//2,b//2
        u=pins[i]|pins[j]
        d=1+max(depths[i],depths[j])
        if len(u)>capacity or stages and d>stages:
            # Both children start a new cut here. Unrelated uses can
            # keep a smaller support, and shared descendants are allowed.
            roots.update([i,j]);u=frozenset({i,j}-{0});d=1
        pins[k]=u;depths.append(d)
    for k in roots:
        if k<=src.n or len(pins[k])<3:continue
        level[len(pins[k])].append(k)
    return sorted((k for depth in sorted(level,reverse=True) for k in level[depth]),
                  key=lambda i:(-len(pins[i]),-depths[i],i)),pins

def groups(src,capacity,stages):
    roots,pins=boundary(src,capacity,stages)
    bins=[];lookup=defaultdict(set)
    for k in roots:
        choices=Counter()
        for i in sorted(pins[k]):choices.update(lookup[i])
        def eligible(idx):
            prior,keys=bins[idx]
            return len(keys)<24 and len(prior|pins[k])<=capacity and choices[idx]>=2
        j=max((i for i in choices if eligible(i)),
              key=lambda i:(choices[i],-len(bins[i][0]),-i),default=None)
        if j is None:j=len(bins);bins.append((set(),[]))
        keys,out=bins[j]
        keys.update(pins[k]);out.append(k)
        for i in pins[k]:lookup[i].add(j)
    bins.sort(key=lambda t:(-len(t[1]),-len(t[0]),min(t[1])))
    return bins,pins

def table(src,pins,leaves,root):
    m,cols=axes(len(leaves))
    known={key:col for key,col in zip(leaves,cols,strict=True) if key in pins}
    known[0]=0
    def read(v):
        k=v//2
        if k not in known:
            if k<=src.n:raise ArithmeticError('incomplete support')
            a,b=src.gates[k]
            known[k]=read(a)&read(b)
        return known[k]^(m if v&1 else 0)
    return read(root*2),set(known)-pins-{0}

def bind(src,policy,*,capacity=9,stages=0,limit=96,growth=1.2):
    if not (4<=capacity<=12 and 0<=stages<=32 and 1<=limit<=512 and .3<=growth<=3.):
        raise ValueError('cofactor bounds')
    blocks,pins=groups(src,capacity,stages)
    stats=Counter(blocks=len(blocks),inputs=src.n,outputs=len(src.out),original=src.score()[0])
    active={}
    proof=hashlib.sha256()
    for leaves,keys in blocks[:limit]:
        n=len(leaves);leaves=sorted(leaves)
        rows=[];cost=set()
        for k in keys:
            value,gates=table(src,pins[k],leaves,k)
            rows.append(value)
            cost.update(gates)
        changing=hasattr(policy,'synthesize')
        if changing and n>9:
            stats.update(too_many_inputs=1)
            continue
        candidate=Graph(n)
        args=[2*(j+1) for j in range(n)]
        if changing:
            result,order,price,measures=policy.synthesize(candidate,args,rows)
            stats.update(changes=len(order[0]))
        else:
            order,price,measures=search(n,rows,policy)
            result=construct(candidate,args,rows,order)
        candidate.out=result+args
        _,_,answer=candidate.tables(candidate.out)
        if answer[:len(keys)]!=rows:raise ArithmeticError('cofactor synthesis failed')
        stats.update(tried=1,truth_bits=len(keys)<<n,proxy=price,transitions=measures)
        changed=candidate.score()[0]
        if changed>growth*len(cost):continue
        if any(k in active for k in keys):raise ArithmeticError('overlapping drivers')
        # A pin of a sibling can be later than this root. It must be
        # absent from the support of each implementation we retain.
        for k,lit in zip(keys,result,strict=True):
            deps={leaves[i-1] for i in candidate.support(lit)}
            # A reversible change can introduce a redundant dependency
            # that cancels logically. Never materialize a forward edge.
            if changing and any(i>=k for i in deps):
                stats.update(skipped_forward=1)
                continue
            if not changing and not deps<=pins[k]:
                raise ArithmeticError('unexpected formal support')
            active[k]=(candidate,lit,leaves)
        proof.update(repr((keys,leaves,rows,order,changed)).encode())
        stats.update(used=1,old_estimate=len(cost),new_estimate=changed,drivers=len(keys))
    h=Graph(src.n)
    mapped=[2*j for j in range(src.n+1)]
    def val(z):return mapped[z//2]^(z&1)
    cache={}
    for k,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
        if k in active:
            child,root,leaf=active[k]
            def load(z):
                i=z//2
                if i==0:return z
                if i<=child.n:
                    if leaf[i-1]>=k:raise ArithmeticError('future signal')
                    return mapped[leaf[i-1]]^(z&1)
                tag=(child,i)
                if tag not in cache:
                    u,v=child.gates[i]
                    cache[tag]=h.AND(load(u),load(v))
                return cache[tag]^(z&1)
            r=load(root)
        else:r=h.AND(val(a),val(b))
        mapped.append(r)
    h.out=list(map(val,src.out))
    h=h.prune()
    return h,dict(stats,program=proof.hexdigest(),nodes=h.score()[0],height=h.score()[1])
