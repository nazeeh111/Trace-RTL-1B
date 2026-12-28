"""Bounded search over changes of basis on the edges of a logic tree.

A shared reservoir of signs is generated deterministically before any
prices are computed. Classical beam search scores each sign using already
retained children. Neural variants see Boolean statistics and narrow
each reservoir before the expensive parent-child combinations are formed.
Every finished tree carries a full proof obligation.
"""
from treeplex import Search,Instance,library,analyze,Counter,program,time,sha,Path,raw,np,require
from spin import (energy,fields as producer,restore as inner,code as local,torch)
from surround import (fields as consumer,restore as context,code as global_model,indices,bits)
from symbols import basis
from seams import subsets


def code():return sha(Path(__file__).read_bytes()+(local()+global_model()).encode())


def load_model(path):
    from spin import read
    h,_=read(path)
    restore=context if h['kind']=='full-tree-prices' else inner
    return restore(path)


def ranks(table,c):
    return (consumer if hasattr(table,'direction') else producer)(table,c)


def pool(mask,max_signs,rng):
    # Inversion of the complete wire carries zero cost. Fix one mode.
    low=mask&(mask-1)
    if 1<<low.bit_count()<=max_signs:
        return np.array(sorted(subsets(low)),dtype=np.uint32)
    require(low.bit_length()<=32,'orientation representation')
    vals=[0,low]
    singles=[1<<i for i in indices(low)]
    vals.extend(singles)
    vals.extend([low^w for w in singles])
    s=dict.fromkeys(vals)
    while len(s)<max_signs:
        for v in rng.integers(0,1<<32,size=max_signs,dtype=np.uint32):s[int(v)&low]=None
    return np.asarray(list(s)[:max_signs],dtype=np.uint32)


def reservoirs(c,cap,seed):
    require(c.count<=32 and cap>=2,'sign reservoir')
    rng=np.random.default_rng(seed)
    return {u:pool(c.active[u],cap,rng) if u in c.splits and u!=c.root else
              np.asarray([0],np.uint32) for u in c.outputs}


def spins(mask,words):
    active=np.asarray(indices(mask),dtype=np.uint32)
    return 1.-2.*((words[:,None]>>active[None])&1).astype(np.float32)


def geometric(c,u,signs):
    """Prefer orientations making distinct mode responses coincide."""
    vals=[c.outputs[u][i] for i in indices(c.active[u])]
    k=np.array([[1.-2.*(a^b).bit_count()/(1<<c.d) for a in vals] for b in vals],dtype=np.float32)
    return -np.sum(signs*(signs@k),axis=1)


def predicted(c,role,net,domains,seed):
    require(role in ('network','geometry','random','canonical','beam','present'),'role')
    params=ranks(net,c) if role=='network' else None
    rng=np.random.default_rng(seed)
    scores={}
    for u,v in domains.items():
        if len(v)==1:continue
        s=spins(c.active[u],v)
        if role=='network':scores[u]=energy(params[u],s)
        elif role=='geometry':scores[u]=geometric(c,u,s)
        elif role=='random':scores[u]=rng.random(len(v))
        elif role=='canonical':scores[u]=np.arange(len(v))
    return scores


def choose(candidates,scores,count):
    require(np.isfinite(scores).all(),'nonfinite proposal')
    return candidates[np.argsort(scores,kind='stable')[:count]]


def solve(c,role,net=None,width=1,cap=128,seed=321,lib=None):
    require(width>0 and cap>=width,'search budget')
    lib=lib or library()
    if role in ('exact','neutral','myopic','left') or c.root.bit_count()<2:
        return analyze(c,role if c.root.bit_count()>1 else 'neutral',lib,budget=7500000)
    start=time.process_time()
    q=Search(c,'neutral',lib,budget=10000000)
    q.rule=role
    q.domains=reservoirs(c,cap,seed)
    length=sum(len(v) for v in q.domains.values())
    scores=predicted(c,role,net,q.domains,seed+19)
    prediction=time.process_time()-start
    for u in sorted(q.domains):
        domain=q.domains[u]
        if len(domain)>width and role not in ('beam','present'):
            q.domains[u]=choose(domain,scores[u],width)
        q.step(u,save=role=='present')
        if len(domain)>width and role in ('beam','present'):
            prices=q.cost[u]
            if role=='present':
                prices=np.stack([q.branches[a,b][0].min((1,2)) for a,b in c.splits[u]]).min(0)
            keep=np.argsort(prices,kind='stable')[:width]
            for item in (q.cost,q.depth,q.domains):item[u]=item[u][keep]
    rec=q.result(start)
    expr=c.materialize(q.policy,lib)
    rec.update(reservoir=length,prediction=prediction,width=width,cap=cap,
               cpu=time.process_time()-start)
    return expr,rec
