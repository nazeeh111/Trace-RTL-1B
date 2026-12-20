"""Globally extract a shared acyclic program from a signed choice graph.

One integer variable per implementation. Each selected implementation
requires its input classes. Multiple users pay once. Separation constraints
exclude dependency cycles and paths beyond the requested depth. Every result
is independently decoded, even when the MIP reaches its node bound.
"""
from collections import Counter
import math
import numpy as np
from unify import Graph

def available(pool):
    live=set(v>>1 for v in pool.out if v>>1>pool.n)
    stack=list(live)
    while stack:
        node=stack.pop()
        if not pool.candidates[node]:raise ArithmeticError('no implementation')
        for a,b,_ in pool.candidates[node]:
            for x in [a>>1,b>>1]:
                if x not in live and x>pool.n:
                    live.add(x)
                    stack.append(x)
    return sorted(live)

def cost(obs,price):
    charge,typed,n,_,_=obs
    if price=='unit':return 1.
    if price=='typed':return typed/n
    return .03+(1.-price)*typed/n+price*charge/n

def realize(pool,choices,limit=None):
    g=Graph(pool.n)
    ids={k:k*2 for k in range(pool.n+1)}
    route={}
    path=[];active=set()
    class Cycle(Exception):pass
    def wire(x):
        k=x>>1
        if k in ids:return ids[k]^(x&1)
        if k in active:
            raise Cycle(path[path.index(k):])
        active.add(k);path.append(k)
        a,b,p=choices[k]
        u=wire(a);v=wire(b)
        route[k]=max((a>>1,b>>1),key=lambda j:g.level[ids[j]>>1])
        value=g.AND(u,v)^p
        path.pop();active.remove(k)
        ids[k]=value
        return value^(x&1)
    try:g.out=[wire(v) for v in pool.out]
    except Cycle as e:return None,e.args[0]
    if limit is not None and g.score()[1]>limit:
        x=max(pool.out,key=lambda a:g.level[ids[a>>1]>>1])>>1
        bad=[]
        while x>pool.n:
            bad.append(x)
            x=route[x]
        return None,bad
    return g.prune(),None

def flow(pool,price,rounds=3,penalty=.14,*,prior=None,strength=0.):
    """Common deterministic fanout-weighted baseline and MIP warm start."""
    nodes=available(pool)
    roots=[k>>1 for k in pool.out if k>>1>pool.n]
    estimates=Counter()
    for k in nodes:
        for x,y,_ in list(pool.candidates[k])[:1]:
            estimates[x>>1]+=1;estimates[y>>1]+=1
    ranks={j:0. for j in range(pool.n+1)}
    heights={j:0 for j in ranks}
    best=math.inf
    prefer={}
    for turn in range(rounds):
        order={}
        # Only previously solved classes can be used on the first pass.
        for j in nodes:
            options=[]
            for (a,b,p),r in pool.candidates[j].items():
                u,v=a>>1,b>>1
                if u not in ranks or v not in ranks:continue
                value=cost(r,price)+ranks[u]+ranks[v]
                height=1+max(heights[u],heights[v])
                # Only bias the local competition. Propagating an advantage
                # recursively would charge it again at every ancestor.
                delta=0. if prior is None else prior.get((j,(a,b,p)),0.)
                quality=value+penalty*height+strength*(.55+value)*delta
                options.append((quality,value,height,(a,b,p)))
            options.sort()
            _,v,h,_=options[0]
            ranks[j]=v/max(estimates[j],1)
            heights[j]=h
            order[j]=[k[-1] for k in options]
        chosen={}
        refs=Counter(roots)
        active=set()
        def set_gate(k):
            if k<=pool.n or k in chosen:return True
            if k in active:return False
            active.add(k)
            for op in order[k]:
                a,b,_=op
                if set_gate(a>>1) and set_gate(b>>1):
                    chosen[k]=op
                    active.remove(k)
                    return True
            active.remove(k)
            return False
        if not all(set_gate(k) for k in roots):raise ArithmeticError('missing acyclic extraction')
        # Only the reachable cone is charged, excluding any exploratory choices.
        keep={};stack=roots[:]
        while stack:
            u=stack.pop()
            if u<=pool.n or u in keep:continue
            a,b,p=keep[u]=chosen[u]
            for k in [a>>1,b>>1]:
                refs[k]+=1
                stack.append(k)
        for j in nodes:estimates[j]=.25*estimates[j]+.75*max(1,refs[j])
        g,_=realize(pool,keep)
        score=sum(cost(pool.candidates[j][op],price) for j,op in keep.items())+penalty*g.score()[1]
        if score<best:best,prefer=score,keep
    return prefer

def optimize(pool,price,depth=0,max_nodes=48,passes=5,seed=43):
    import highspy
    options=pool.candidates
    nodes=available(pool)
    hint=flow(pool,price)
    fallback,_=realize(pool,hint)
    if not nodes:return fallback,dict(status='inputs')
    if len(nodes)>800 or sum(len(options[j])>1 for j in nodes)>150:
        return fallback,dict(status='over size limit',fallback=True)
    model=highspy.Highs()
    for k,v in [('output_flag',False),('time_limit',15.),('threads',1),('parallel','off'),('random_seed',seed),
                ('mip_max_nodes',max_nodes),('mip_rel_gap',.002),('mip_detect_symmetry',False)]:
        if model.setOptionValue(k,v)!=highspy.HighsStatus.kOk:raise ValueError(k)
    index={}
    prices=[]
    cols={j:[] for j in nodes}
    for j in nodes:
        for op,r in options[j].items():
            index[j,op]=len(prices);cols[j].append(len(prices))
            prices.append(cost(r,price))
    m=len(prices)
    def check(status):
        if status==highspy.HighsStatus.kError:raise ValueError('MIP operation')
    check(model.addCols(m,np.array(prices),np.zeros(m),np.ones(m),0,[],[],[]))
    indices=np.arange(m,dtype=np.int32)
    check(model.changeColsIntegrality(m,indices,np.ones(m,dtype=np.uint8)))
    roots=set(k>>1 for k in pool.out)
    lo=[];hi=[];start=[];ids=[];coefficient=[]
    def row(pos,neg=(),lower=0,upper=1):
        lo.append(lower);hi.append(upper);start.append(len(ids))
        ids.extend(pos);coefficient.extend([1.]*len(pos))
        ids.extend(neg);coefficient.extend([-1.]*len(neg))
    for j in nodes:
        row(cols[j],lower=int(j in roots))
        for op in options[j]:
            for c in (op[0]>>1,op[1]>>1):
                if c>pool.n and c not in roots:row(cols[c],[index[j,op]])
    check(model.addRows(len(lo),np.array(lo,dtype=float),np.array(hi,dtype=float),len(ids),
                        np.array(start,np.int32),np.array(ids,np.int32),np.array(coefficient)))
    init=np.zeros(m)
    init[[index[i,v] for i,v in hint.items()]]=1.
    check(model.setSolution(m,indices,init))
    stats=dict(classes=len(nodes),options=m,steps=0,exclusions=0,status='incomplete',nodes=0)
    for turn in range(passes):
        check(model.run())
        if model.getModelStatus()==highspy.HighsModelStatus.kTimeLimit:
            stats['status']='time limit'
            break
        sol=model.getSolution()
        info=model.getInfo()
        stats.update(steps=turn+1,status=model.modelStatusToString(model.getModelStatus()),nodes=stats['nodes']+int(info.mip_node_count))
        if not sol.value_valid:break
        raw=sol.col_value
        if max(abs(v-round(v)) for v in raw)>1e-5:break
        present={j:o for (j,o),i in index.items() if raw[i]>.5}
        if len(present)!=sum(v>.5 for v in raw):raise ArithmeticError('multiple definitions')
        g,bad=realize(pool,present,depth or None)
        if g is not None:
            stats['objective']=float(info.objective_function_value)
            if math.isfinite(info.mip_gap):stats['gap']=float(info.mip_gap)
            stats['selected']=len(present)
            use=Counter()
            for j,op in present.items():
                names=options[j][op][3]
                if len(names)==1:use[next(iter(names))]+=1
            stats['unique_by_source']=dict(sorted(use.items()))
            return g,stats
        forbidden=[index[k,present[k]] for k in bad]
        stats['exclusions']+=1
        check(model.addRow(0.,len(forbidden)-1.,len(forbidden),np.array(forbidden,np.int32),np.ones(len(forbidden))))
    stats['fallback']=True
    return fallback,stats
