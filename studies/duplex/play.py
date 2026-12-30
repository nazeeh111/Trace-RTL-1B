"""Autoregressive decoder construction from held-out synthetic parents.

Every policy starts with the same unassigned hardware template. It
must produce a complete program before any whole-word quality estimate.
The oracle can pay for rollout labels during play. Account for it as
search, even if just one final design is sent to the mapper.
"""
from pinboard import (Path,np,torch,raw,sha,cpu,time,resource,Counter,json,require,read,
    argparse,training,unpack,pack,Instantiated,Frame,Domain,cost,cheapest,complete,basis,
    support,number,branch,packet,bind,lru_cache,db_open,fetch,zlib,code as source,
    dataclass,options,nearest,bound,dataset,batch,defaultdict)
from trajectory import layout
from neural import load,digest
from mix import factors,make,outcome,stamp,validate,code as renderer
from predicates import exact


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('neural.py').read_bytes()
               +(source()+renderer()).encode())


def weights(items):
    nets={}
    notes={}
    for row in items:
        tag,filename=row.split('=',1)
        path=Path(filename)
        net,meta=load(path)
        require(tag not in nets,'duplicate model')
        nets[tag]=net
        notes[tag]=dict(sha256=digest(path.read_bytes()),model=meta)
    return nets,notes


def myopic(s):
    # Directly computed counterpart of f[26], avoiding floating-point
    # rounding of an integer control score.
    return cost(s)+10*bound(s)


def trace_key(c):return tuple(sorted(c.trace))


def beam(root,budget,lanes):
    done={}
    width=lanes
    choices=0
    seen=set()
    queue=[root]
    while queue:
        nxt=[]
        for s in queue:
            if not s.forced:
                done[trace_key(s)]=s
                continue
            if budget<=0:continue
            budget-=1
            for _,v in options(s):
                if v.bits in seen:continue
                seen.add(v.bits)
                choices+=1
                nxt.append((myopic(v),len(v.forced),v))
        queue=[v for _,_,v in sorted(nxt,key=lambda p:p[:2])[:width]]
    if not done:return root,choices
    return min(done.values(),key=cost),choices


def find(dom,policy,nets,rng):
    s=dom.initial.solved()
    ops=[]
    comparisons=0
    calls=0
    best=None
    if policy in ('nearest','reverse'):
        ans,settings=nearest(s,policy=='reverse')
        return ans,settings,ops,1,0
    if policy=='local':
        settings=bind(unpack(dom.key),dom.values,'local',rng)
        return layout(dom,settings),settings,ops,1,0
    if policy=='first':
        settings=bind(unpack(dom.key),dom.values,'first',rng)
        return layout(dom,settings),settings,ops,1,0
    if policy=='dfs64':
        (price,trace),count,memo=exact(s,64)
        for j,x in trace:
            if j in s.forced:s=s.next(j,x)
        require(cost(s)==price,'dfs reconstruction')
        return s,dom.solve(s)[1],trace,memo,count
    if policy.startswith('beam'):
        q=int(policy[4:])
        s,comparisons=beam(s,dom.width*q,q)
        require(not s.forced,'incomplete beam')
        return s,dom.solve(s)[1],s.trace,comparisons,0
    while s.forced:
        if policy in nets:
            pairs,f,c=batch(s)
            i=int(nets[policy].scores(f,c).argmax())
            calls+=1
        else:
            pairs=list(options(s))
            if policy=='random':i=int(rng.integers(len(pairs)))
            elif policy in ('myopic','immediate','residual'):
                score={'myopic':myopic,'immediate':cost,'residual':bound}[policy]
                i=min(range(len(pairs)),key=lambda j:score(pairs[j][1]))
            elif policy in ('roll','teacher'):
                prices=[]
                for j,(_,a) in enumerate(pairs):
                    values=[]
                    for z in range(2 if a.forced else 1):
                        proposal,settings=nearest(a,bool(z))
                        price=cost(proposal)
                        values.append(price)
                        calls+=1
                        if best is None or price<best[0]:best=price,proposal,settings
                    prices.append(min(values))
                i=int(np.argmin(prices))
            else:raise ValueError('unknown policy '+policy)
        comparisons+=len(pairs)
        op,s=pairs[i]
        ops.append(op)
    if policy=='teacher' and best is not None:
        return best[1],best[2],ops,comparisons,calls
    return s,dom.solve(s)[1],ops,comparisons,calls


def attempt(row,v,key,nets,names,seed,layout_name,phase,encoding,check=True):
    dom=Domain.make(v,key)
    origin=unpack(key)
    k=len(factors(origin))
    adj=None if not k else max(0,k-phase)
    require(not phase or k,'shifted boundary unavailable')
    result={}
    graphs={}
    w=row['width']
    for arm in names:
        rng=np.random.default_rng(seed)
        t=cpu()
        state,prog,ops,comparisons,calls=find(dom,arm,nets,rng)
        decode=cpu()-t
        require(trace_key(state)==trace_key(layout(dom,prog)),'program hash')
        Instantiated.checked(v,origin,prog)
        g=make(key,v,prog,w,adj,encoding,layout_name)
        idx=sha(g.binary())
        graphs[idx]=g
        result[arm]=dict(settings=prog,fee=cost(state),choices=ops,queries=comparisons,
                         evaluations=calls,graph=idx,score=g.score(),decode=decode,cpu=cpu()-t)
    verify=cpu()
    proof=validate(v,w,graphs) if check else None
    return dict(key=key.hex(),result=result,nodes=proof,verify=cpu()-verify),graphs


def battle(src,nets,a):
    row,v,keys=src
    names=a.controls+list(nets)
    require(len(names)==len(set(names)),'duplicate arm')
    graphs={}
    runs=[]
    t=cpu()
    for j,key in enumerate(keys[:a.take]):
        seed=a.seed+int(row['digest'][:8],16)+j
        r,g=attempt(row,v,key,nets,names,seed,a.layout,a.phase,a.encoding)
        runs.append(r)
        graphs.update(g)
    h=cpu()
    metrics=outcome(graphs) if a.map else {}
    return dict(parent=row['digest'],family=row['family'],width=row['width'],runs=runs,
                metrics=metrics,cpu=cpu()-t,mapping=cpu()-h)


def tally(row,ref,d,counts):
    metrics=row['metrics']
    counts.update(rows=1,programs=len(row['runs']),cpu=row['cpu'],mapping=row['mapping'],
                  maps=len(metrics),error=sum('error' in q for q in metrics.values()))
    for r in row['runs']:
        base=r['result'][ref]
        b=metrics.get(base['graph'],{})
        for k,x in r['result'].items():
            c=d[k]
            g=1-x['fee']/max(1,base['fee'])
            c.update(n=1,decode=x['decode'],win=int(g>0),tie=int(g==0),points=100*g,fee=x['fee'],
                     queries=x['queries'],evals=x['evaluations'],same=x['graph']==base['graph'],
                     graph=100*(1-x['score'][0]/max(1,base['score'][0])))
            if metrics:
                y=metrics[x['graph']]
                ok=y.get('slack',-1)>=0
                c.update(feasible=int(ok))
                if ok and b.get('slack',-1)>=0:
                    rate=100*(1-y['area']/b['area'])
                    c.update(paired=1,better=int(rate>0),tied=int(rate==0),area=rate,positive=max(0.,rate),
                             slack=y['slack']-b['slack'])


def show(counts,d):
    print('measure',dict(counts),resource.getrusage(0).ru_maxrss,flush=True)
    for k,c in d.items():
        n=c['n']
        msg=[k,n,'wins',c['win'],c['tie'],'mean',round(c['points']/n,4),round(c['graph']/n,4),
             round(c['decode'],4),'same',c['same']]
        if counts['maps']:
            m=c['paired']
            msg+=['paired',m,c['feasible'],c['better'],c['tied'],
                  round(c['area']/max(1,m),4),round(c['positive']/max(1,m),4)]
        print(*msg,flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    nets,notes=weights(a.model)
    data=training(a.src,a.book,a.end)
    cfg=dict(code=code(),data=sha(raw(read(a.book))),models=notes,arms=a.controls,take=a.take,seed=a.seed,
             render=[a.layout,a.phase,a.encoding],measurement=stamp() if a.map else None)
    print('configuration',sha(raw(cfg)),flush=True)
    db=db_open(a.out,cfg)
    d=defaultdict(Counter)
    counts=Counter()
    for i in range(a.start,a.end,a.stride):
        src=data[i]
        key=src[0]['digest'],'train',i
        r=fetch(db,key)
        if r is None:
            r=battle(src,nets,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(r),5)))
        require(r['parent']==src[0]['digest'] and [e['key'] for e in r['runs']]==
                [k.hex() for k in src[2][:a.take]],'changed base')
        tally(r,a.controls[0],d,counts)
        if counts['rows']<=2 or counts['rows']%16==0:show(counts,d)
    show(counts,d)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','out'):p.add_argument(k,type=Path)
    p.add_argument('--controls',nargs='+',default='nearest first myopic immediate random beam4 roll teacher'.split())
    p.add_argument('--model',nargs='+',default=[])
    p.add_argument('--layout',default='2')
    p.add_argument('--map',action='store_true')
    for k,x in dict(phase=0,encoding=1,take=1,start=256,end=320,stride=1,seed=5311).items():
        p.add_argument('--'+k,type=int,default=x)
    return p


if __name__=='__main__':run(parser().parse_args())

