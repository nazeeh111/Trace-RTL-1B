"""Learn from gate interventions inside alternative carry algebras.

Generate the marginal search domain, before considering any completed
price. Select inexpensive and apparently difficult continuations for
training, break one apart into both prefixes, and test the reverse order.
This measurement table is never consulted on a new parent at inference.
"""
from algebra import (Relation,Task,generate,static,restore,arm,sha,raw,require,np,cpu,time,
            Counter,resource,read,Path,library,reference,outcome,composition,argparse,json,stamp,
            db_open,fetch,random,zlib,shared,LABELS,contract,gate_seeds,GATES,code as algebra)
from projection import (predict,path,position,grammar,N,base64,code as geometry)


def code():return sha(Path(__file__).read_bytes()+(algebra()+geometry()).encode())


def shortlist(q,limit,salt):
    ok=np.flatnonzero(q[:,0]>=0)
    require(len(ok)>0 and ok[0]==0,'no completion')
    rng=np.random.default_rng(salt)
    rank=ok[np.lexsort((rng.random(len(ok)),q[ok,0]))]
    # Keep every single edit. The remaining slots start from the
    # lowest projected prices. Other feasible pairs form a random tail.
    ids=list(dict.fromkeys([int(i) for i in ok if i<=N]+rank[:limit].tolist()))
    return np.array(ids,dtype=np.int32)


def domain(task,r,n):
    q,p,f=predict(task,grammar())
    seed=int(r['digest'][:12],16)
    ids=shortlist(q,n,seed)
    return ids,q,p,f


def plan(task,r,limit,options):
    ids,q,_,_=domain(task,r,limit)
    costs,_=task.run(grammar()[ids])
    require((costs[:,0]>=0).all() and np.array_equal(costs[:,2]+q[ids,7],q[ids,0]),'projection')
    charge=costs[:,0]
    active=np.flatnonzero(ids>N)
    require(len(active)>0,'no pair')
    small=active[charge[active].argsort(kind='stable')]
    single=np.flatnonzero((ids>0)&(ids<=N))
    single=single[charge[single].argsort(kind='stable')]
    broad=small.copy()
    np.random.default_rng(int(r['digest'][12:24],16)).shuffle(broad)
    ranking=[0]+list(single[:options])+list(small[:options])+list(broad[:options//2])
    memo={}
    w=r['width']
    for j in ranking:
        k=int(ids[j])
        if k in memo:continue
        b=task.lower(path(k),costs[j])
        memo[k]=(b,composition(b,w),int(charge[j]))
    root=memo[0][2]
    first=min((i for i in memo if 0<i<=N),key=lambda i:memo[i][1])
    pairs=[i for i in memo if i>N]
    best=min(pairs,key=lambda i:memo[i][1])
    def interesting(i):
        a,b=path(i)
        x,y=position((a,)),position((b,))
        return a!=b and q[position((b,a)),0]>=0 and all(
             int(charge[ids==p][0])>root for p in (x,y) if (ids==p).any()) and all((ids==p).any() for p in (x,y))
    challenge=min((i for i in pairs if interesting(i)),key=lambda i:memo[i][1],default=best)
    a,b=path(challenge)
    tags=dict(root=0,one=first,proxy=best,price=int(ids[small[0]]),
              experiment=challenge,first=position((a,)),second=position((b,)),swap=position((b,a)))
    choices=dict.fromkeys(tags.values())
    keys=list(choices)
    variations,_=task.run(grammar()[keys])
    e={}
    pool={}
    for i,line in zip(keys,variations,strict=True):
        require((line[0]>=0)==(q[i,0]>=0),'swapped feasibility')
        rec=e[i]=dict(path=path(i),price=int(line[0]),floor=int(q[i,0]))
        if line[0]<0:continue
        if i in memo:b=memo[i][0]
        else:b=task.lower(path(i),line)
        g=b.graph(w,'bk')
        h=sha(g.binary())
        rec.update(graph=h,nodes=g.score(),proxy=composition(b,w),words=sha(raw([b.cols,b.witness])))
        pool[h]=g
    require(charge.min()>=0 and charge.max()<255,'cost packing')
    blob=charge.astype(np.uint8).tobytes()
    trace=dict(count=len(ids),ids=sha(ids.tobytes()),prices=base64.b64encode(blob).decode(),
          fee=sha(blob),tags=tags,actions={str(k):v for k,v in e.items()})
    return trace,pool


def run_case(r,lib,a):
    t=cpu()
    wall=time.monotonic()
    w=r['width']
    s=arm(r)
    words=restore(r)
    k=a.encoding
    task=contract(words,s,k,lib)
    trace,pool=plan(task,r,a.limit,a.options)
    controls={}
    def add(tag,b):
        g=b.graph(w,'bk')
        h=sha(g.binary())
        pool[h]=g
        controls[tag]=dict(graph=h,score=g.score(),words=sha(raw([b.cols,b.witness])))
    rel=Relation(words,s)
    add('static',static(rel,lib)[1])
    cat,_=generate(Task(rel,lib),w,'catalogue',None,None)
    add('catalogue',cat[0][1])
    base=gate_seeds(task,[()]+[(i,) for i in range(N)],w,6)
    add('single',min(base,key=lambda v:v[1]['proxy'])[0])
    record=dict(style=s,encoding=k,trace=trace,controls=controls)
    seal=sha(raw(record))
    prep=cpu()-t
    u,y=reference(words,w)
    for h,g in pool.items():require(sha(g.binary())==h and u.load(g)==y,'graph mismatch')
    proof=cpu()-t-prep
    m=outcome(pool)
    return dict(parent=r['digest'],meta=record,seal=seal,metrics=m,proof=proof,prep=prep,
                cpu=cpu()-t,wall=time.monotonic()-wall,nodes=len(u.nodes))


def score(v,z):
    m=v['meta']
    require(sha(raw(m))==v['seal'],'seal')
    c=m['trace']
    acts={name:c['actions'][str(j)] for name,j in c['tags'].items()}
    z.update(n=1,programs=c['count'],graphs=len(v['metrics']),proof=v['proof'],cpu=v['cpu'],
              failed=sum('area' not in t for t in v['metrics'].values()),
              late=sum(t.get('slack',0)<0 for t in v['metrics'].values()))
    good={k:v['metrics'][a['graph']]['area'] for k,a in {**m['controls'],**acts}.items()
          if v['metrics'].get(a.get('graph'),{}).get('slack',-1)>=0}
    if not all(k in good for k in m['controls']):return
    z['eligible']+=1
    ref=min(good[k] for k in m['controls'])
    pair=min((good[k] for k in ('experiment','price','proxy','swap') if k in good),default=None)
    if pair is not None:
        z.update(covered=1,win=pair<ref,gain=100*(1-pair/ref))
    if not all(k in good for k in ('root','first','second','swap','experiment')):return
    ok=min(good['first'],good['second'])>good['root'] and good['experiment']<min(ref,good['root'],good['swap'])
    z.update(complete=1,delayed=ok)


def run(a):
    lib=library()
    book=read(a.book)
    cfg=dict(engine=code(),technology=stamp(),book=sha(raw(book)),limit=a.limit,
              encoding=a.encoding,options=a.options)
    d=db_open(a.out,cfg)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            v=run_case(r,lib,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'identity')
        score(v,z)
        if z['n']<=3 or z['n']%8==0:print(i,{k:round(v,4) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    for k,v in dict(limit=2048,options=10,start=3456,end=3712,stride=1,encoding=2).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
