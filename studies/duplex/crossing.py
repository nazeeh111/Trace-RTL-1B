"""Factorial interventions on an entire arithmetic / control word.

Collect all eight potential outcomes of a change to the repeated cell,
one to its decoder and one to the placement of the prefix boundary.
Each proposal is fixed before the first implementation. Preserve cube
identities even if a factor has no effect. A word-level proof precedes
the ABC, mapped CEC, Yosys and OpenSTA label. These are training labels
and can never authorize RTL delivery.
"""
from play import (Path,np,torch,raw,sha,cpu,time,resource,Counter,json,require,read,
    argparse,training,unpack,pack,Instantiated,Frame,Domain,cost,cheapest,complete,basis,
    support,number,branch,packet,bind,lru_cache,db_open,fetch,zlib,code as policy,find,
    dataclass,options,nearest,bound,dataset,batch,defaultdict,factors,make,outcome,stamp,
    validate,weights,trace_key,layout)
from mix import Inventory,selected
from itertools import product


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def axes(src,inventory,rng,draws,idx):
    row,v,initial=src
    require(initial,'empty initial')
    current=initial[0]
    rank=lambda seed:inventory.rank(v,seed)
    reuse=rank(True)
    open_=rank(False)
    options=list(dict.fromkeys([k for k in open_ if k not in initial]))
    search=[k for k in reuse if k!=current]
    heads=initial[1:]+options+[current]
    for j in range(draws):
        key=(current if j==0 else (search or [current])[0] if j%2==1 else heads[(j-2)%len(heads)])
        if not j:proposed=options+heads
        elif j%2==1:
            pool=options[:20] or heads
            proposed=[pool[int(i)] for i in rng.permutation(len(pool))]+heads
        else:proposed=search+heads
        other=next((x for x in proposed if x!=key),key)
        if not j:decoder=('nearest','beam4')
        elif j%2==1:decoder=('myopic','beam4') if idx%2==0 else ('nearest','teacher')
        else:decoder=('nearest','random')
        style=('2','3','bk','4x')[(idx+j)%4] if j else '2'
        yield (key,other),decoder,style,1+int(j>0 and (idx+j)%3==1)


def build(v,w,keys,names,style,enc,rng,programs,nets):
    graphs={}
    records=[]
    for c,d,e in product((0,1),repeat=3):
        tag=keys[c],names[d]
        if tag not in programs:
            start=cpu()
            dom=Domain.make(v,keys[c])
            state,assignment,actions,n,fees=find(dom,names[d],nets,rng)
            require(trace_key(state)==trace_key(layout(dom,assignment)),'bad program')
            Instantiated.checked(v,unpack(keys[c]),assignment)
            programs[tag]=dict(plan=assignment,trace=actions,charge=cost(state),actions=n,
                               calls=fees,cpu=cpu()-start)
        program=programs[tag]
        length=len(factors(unpack(keys[c])))
        position=max(0,length-e) if length else None
        g=make(keys[c],v,program['plan'],w,position,enc,style)
        index=sha(g.binary())
        graphs[index]=g
        records.append(dict(address=[c,d,e],graph=index,raw=g.score(),fee=program['charge'],
                            position=position,chain=length))
    return dict(keys=[k.hex() for k in keys],decoder=names,style=style,encoding=enc,vertices=records),graphs


def instance(src,inventory,idx,draws,seed,measure=True):
    start=cpu()
    row,v,initial=src
    rng=np.random.default_rng(seed+int(row['digest'][:10],16))
    programs={}
    graphs={}
    plans=[]
    for keys,methods,style,enc in axes(src,inventory,rng,draws,idx):
        plan,pool=build(v,row['width'],keys,methods,style,enc,rng,programs,{})
        graphs.update(pool)
        plans.append(plan)
    elapsed=cpu()-start
    t=cpu()
    proof=validate(v,row['width'],graphs)
    checked=cpu()-t
    t=cpu()
    labels=outcome(graphs) if measure else {}
    mapped=cpu()-t
    return dict(parent=row['digest'],family=row['family'],width=row['width'],nodes=proof,draws=plans,
                policies=[[k.hex(),name,data] for (k,name),data in programs.items()],measurements=labels,
                build=elapsed,proof=checked,mapping=mapped,cpu=cpu()-start)


def gain(items):return 100.*(1.-min(items)/items[0])


def summary(d,s):
    metrics=s['measurements']
    d.update(parents=1,build=s['build'],proof=s['proof'],cpu=s['cpu'],mapping=s['mapping'],
             graphs=len(metrics),errors=sum('error' in m for m in metrics.values()))
    if not metrics:return
    for row in s['draws']:
        labels=[metrics[q['graph']] for q in row['vertices']]
        ok=[x.get('slack',-100)>=0 for x in labels]
        d.update(cubes=1,vertices=len(ok),valid=sum(ok),complete=int(all(ok)))
        if not ok[0]:continue
        z=np.array([n['area'] if v else np.inf for n,v in zip(labels,ok,strict=True)])
        best=int(np.argmin(z))
        d.update(base=1,any=int(best!=0),oracle=gain(z),single=gain(z[[0,1,2,4]]),
             nonlocal_win=int(z[best]<z[[0,1,2,4]].min()),strict_trap=int(
                 z[best]<z[0] and np.all(z[[1,2,4]]>z[0]) and all(ok)))
        for j,name in [(1,'phase'),(2,'decode'),(4,'cell')]:
            if ok[j]:d.update({name+'_n':1,name+'_points':100.*(1.-z[j]/z[0])})
        for j,k in ((1,2),(2,4),(1,4)):
            if ok[j] and ok[k] and ok[j+k]:
                d.update(pairs=1,joint=(z[j+k]<z[0] and z[j]>z[0] and z[k]>z[0])*1)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store=Inventory.create(a)
    data=training(a.src,a.book,a.end)
    cfg=dict(code=code(),data=sha(raw(read(a.book))),bank=sha(a.bank.read_bytes()),draws=a.draws,
             seed=a.seed,tools=stamp() if not a.no_map else None)
    print('configuration',sha(raw(cfg)),flush=True)
    db=db_open(a.out,cfg)
    d=Counter()
    for i in range(a.start,a.end,a.step):
        src=data[i]
        key=src[0]['digest'],'train',i
        r=fetch(db,key)
        if r is None:
            r=instance(src,store,i,a.draws,a.seed,not a.no_map)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(r),4)))
        require(r['parent']==key[0] and r['draws'][0]['keys'][0]==src[2][0].hex(),'base changed')
        summary(d,r)
        if d['parents']<3 or d['parents']%8==0:
            print(i,{k:round(float(x),4) for k,x in d.items()},resource.getrusage(0).ru_maxrss,flush=True)
    print('end',dict(d))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','bank','out'):p.add_argument(k,type=Path)
    p.add_argument('--no-map',action='store_true')
    for k,x in dict(start=0,end=256,step=1,draws=2,seed=7844).items():
        p.add_argument('--'+k,type=int,default=x)
    run(p.parse_args())

