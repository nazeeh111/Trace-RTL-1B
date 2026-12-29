"""Write ordered gate pairs from uncompleted truth obligations.

One new program per network and constraint. Emit no logic until all
actions have been chosen. Keep every baseline's opportunity to fail,
and treat invalid results as retention in deployment comparisons.
"""
from effects import (Relation,Task,generate,static,restore,arm,sha,raw,require,np,cpu,time,
          Counter,resource,read,Path,library,reference,outcome,composition,argparse,json,stamp,
          db_open,fetch,random,zlib,shared,LABELS,contract,gate_seeds,GATES,
          predict,path,position,grammar,N,base64,code as material)
from precision import (variant,torch,pack,read as header,code as quantization)
from branchset import tokens,discretize,Example


def code():return sha(Path(__file__).read_bytes()+(material()+quantization()).encode())


def slate(task,w,n,k):
    q,p,f=predict(task,grammar())
    ids=np.flatnonzero(q[:,0]>=0)
    require(len(ids)>0,'no legal path')
    # Tie-breaking sees neither repository names nor the cost of
    # completing a path. It can be reproduced on a standalone design.
    seed=int(sha(raw([task.rel.indices,w,task.spec.tolist()]))[:14],16)
    rng=np.random.default_rng(seed)
    order=ids[np.lexsort((rng.random(len(ids)),q[ids,0]))[:n]]
    x,g=tokens(task,w,k)
    return Example('',x,g,order,q[order],p[order],discretize(f[order]),None,{},False,len(order),0,w)


@torch.inference_mode()
def decide(net,t,ex,criterion,limit,target=.08):
    u,v,w=(s.numpy() for s in net(*t))
    require(all(np.isfinite(x).all() for x in (u,v,w)),'nonfinite policy')
    if criterion=='hardware':cost=v+4*np.maximum(0.,target-w)
    elif criterion=='local':cost=u
    elif criterion=='area':cost=v
    else:raise ValueError(criterion)
    order=cost.argsort(kind='stable')[:limit]
    return [dict(events=list(path(int(ex.indices[i]))),energy=float(cost[i]),estimate=float(v[i]),
             timing=float(w[i]),local=float(u[i]),floor=int(ex.costs[i,0]),rank=int(i)) for i in order]


def models(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fingerprint={}
    nets={}
    for key,f,mode,view in a.networks:
        require(key not in nets and key.isidentifier(),'model identity')
        p=Path(f)
        file=p/('last.safetensors' if mode=='float' else 'int8.safetensors')
        fingerprint[key]=[sha(file.read_bytes()),mode,view]
        nets[key]=variant(p,mode),view
        require(fingerprint[key][0]==sha(file.read_bytes()),'model changed')
    return nets,fingerprint


def programs(task,w,n,k,nets,limit):
    tick=cpu()
    ex=slate(task,w,n,k)
    inp=pack([ex])
    spent={'preparation':cpu()-tick}
    seq={}
    for tag,(model,kind) in nets.items():
        t=cpu()
        seq[tag]=decide(model,inp,ex,kind,limit)
        spent[tag]=cpu()-t
    seq['floor']=[dict(events=list(path(int(i)))) for i in ex.indices[:limit]]
    plan=sha(raw(seq))
    t=cpu()
    data={}
    for key,records in seq.items():
        for j,rec in enumerate(records):
            events=tuple(rec['events'])
            line,_=task.run([events])
            require(line[0,0]>=0,'false legal path')
            block=task.lower(events,line[0])
            tag=key+'.'+str(j)
            data[tag]=(block,dict(rec,price=int(line[0,0])))
    spent['complete']=cpu()-t
    return data,plan,spent,ex


def controls(task,w,ex,limit,population):
    # Stronger oracle-style comparator. Perform the full completion
    # for every member of the same domain, rather than only one.
    t=cpu()
    ids=ex.indices
    y,_=task.run(grammar()[ids])
    require((y[:,0]>=0).all(),'domain')
    order=y[:,0].argsort(kind='stable')
    top=[]
    for i in order[:population]:
        k=path(int(ids[i]))
        b=task.lower(k,y[i])
        top.append((b,dict(price=int(y[i,0]),events=list(k),proxy=composition(b,w))))
    ans={}
    require(len(top)>=limit,'comparator')
    for j,(b,q) in enumerate(top[:limit]):ans['all.'+str(j)]=(b,q)
    for j,item in enumerate(sorted(top,key=lambda p:p[1]['proxy'])[:limit]):ans['proxy.'+str(j)]=item
    return ans,cpu()-t


def assess_case(r,nets,a,lib):
    t=cpu()
    wall=time.monotonic()
    words=restore(r)
    w=r['width']
    s=arm(r)
    k=a.encoding
    task=contract(words,s,k,lib)
    data,plan,cost,ex=programs(task,w,a.count,k,nets,a.budget)
    extra,cost['control']=controls(task,w,ex,a.budget,a.expand)
    data.update(extra)
    rel=Relation(words,s)
    p,b=static(rel,lib)
    data['static']=(b,dict(price=p))
    cat,_=generate(Task(rel,lib),w,'catalogue',None,None)
    data['catalogue']=(cat[0][1],dict(price=cat[0][2],events=cat[0][0]))
    opts=gate_seeds(task,[()]+[(i,) for i in range(N)],w,6)
    data['single']=min(opts,key=lambda u:u[1]['proxy'])
    acts={}
    graphs={}
    for tag,(b,q) in data.items():
        g=b.graph(w,'bk')
        h=sha(g.binary())
        graphs[h]=g
        acts[tag]=dict(q,graph=h,whole=g.score(),seal=sha(raw([b.cols,b.witness])))
    meta=dict(actions=acts,choices=plan,style=s,costs=cost)
    seal=sha(raw([acts,plan,s]))
    u,y=reference(words,w)
    t1=cpu()
    for g in graphs.values():require(u.load(g)==y,'equivalence')
    proof=cpu()-t1
    m=outcome(graphs)
    return dict(parent=r['digest'],meta=meta,seal=seal,metrics=m,proof=proof,cpu=cpu()-t,
                wall=time.monotonic()-wall,nodes=len(u.nodes))


def update(v,z):
    m=v['meta']
    a=m['actions']
    require(sha(raw([a,m['choices'],m['style']]))==v['seal'],'action seal')
    z.update(n=1,graphs=len(v['metrics']),late=sum(q.get('slack',0)<0 for q in v['metrics'].values()),
             failed=sum('area' not in q for q in v['metrics'].values()),cpu=v['cpu'],proof=v['proof'])
    bills={k:v['metrics'][t['graph']]['area'] for k,t in a.items()
           if v['metrics'].get(t['graph'],{}).get('slack',-1)>=0}
    if not all(tag in bills for tag in ('static','catalogue','single')):return
    baseline=min(bills[tag] for tag in ('static','catalogue','single'))
    z['eligible']+=1
    for key,y in bills.items():
        if '.' not in key:continue
        gain=100*(1-y/baseline)
        z[key+'.win']+=int(gain>0)
        z[key+'.signed']+=gain
        z[key+'.saved']+=max(0,gain)


def run(a):
    nets,weights=models(a)
    lib=library()
    book=read(a.book)
    cfg=dict(engine=code(),book=sha(raw(book)),technology=stamp(),models=weights,
            budget=a.budget,encoding=a.encoding,count=a.count,expand=a.expand)
    d=db_open(a.out,cfg)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            v=assess_case(r,nets,a,lib)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'input')
        update(v,z)
        if z['n']<=3 or z['n']%8==0:print(i,{k:round(v,3) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',dest='networks',nargs=4,action='append',required=True)
    for k,v in dict(count=384,expand=12,budget=1,encoding=2,start=3712,end=3776,stride=1).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
