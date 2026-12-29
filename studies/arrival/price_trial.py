"""Matched construction trials on heterogeneous arithmetic words."""
from bitprice import (Trial,Path,torch,sha,raw,library,cpu,load,battery,Generator,require,
         read,restore,arm,Counter,sign,argparse,code as policy)
from pressure_test import (lab,validate,outcome,processor,complete,verify,rtl,measure,sources,
             write,json,db_open,zlib,stamp,resource,time,defaultdict,gc,math)
from copy import copy


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def contest(tool,model,cold,a,render=None):
    plans=dict(neural=(model,model,{}),
        pure=(model,model,dict(uniform=True)),forced=(model,model,dict(force=True)),
        depth=(None,None,{}),fixed=(None,None,dict(uniform=True)),
        emit=(model,None,{}),sort=(None,model,{}),
        invented=(cold,cold,{}),shuffle=(model,model,dict(shuffle=767)))
    candidates={}
    offers={}
    prices={}
    signatures={k:sign(b) for k,b in tool.cells.items()}
    for name in a.arms or plans:
        m,r,options=plans[name]
        items,meta=tool.predict(m,r,render=render,limit=3,**options)
        offers[name]=[]
        for g,bid in items:
            require(tool.restore(bid,render).binary()==g.binary(),'unstable output')
            offers[name].append(bid)
            candidates[bid['graph']]=g
        prices[name]=meta
    # Control with no search inside the constructor. Always include the
    # hand-built gate catalogue, a suppression cell and its dual.
    fixed=[]
    native=list(tool.cells)[:5]
    require(set(native)=={'flat2','static','flat0','catalogue','flat1'},'missing analytic arm')
    for key in ('flat2','static','flat1'):
        b=tool.cells[key]
        g=b.graph(tool.w,'bk') if render is None else render(b,'bk')
        h=sha(g.binary())
        candidates[h]=g
        fixed.append(dict(program=[key]*tool.w,tree=dict(mode='bk'),graph=h,score=g.score()))
    offers['standard']=fixed
    return candidates,dict(offers=offers,signatures=signatures,prices=prices,
          width=tool.w,seal=sha(raw([offers,signatures])))


def prepare(v,w,style,lib,net):
    start=cpu()
    options=battery(v,w,style,lib,net)
    return Trial(v,options,w),cpu()-start


def synthetic(row,models,lib,a):
    t=cpu()
    start=time.monotonic()
    m,c,net=models
    values=restore(row)
    w=row['width']
    trial,fee=prepare(values,w,arm(row),lib,net)
    pool,v=contest(trial,m,c,a)
    proposer=cpu()-t
    p=cpu()
    bdd=validate(values,w,pool)
    proof=cpu()-p
    instrument=cpu()
    witness=outcome(pool) if a.map else {}
    cost=cpu()-instrument
    emitted={h:measure(lab.verilog(g),'top') for h,g in pool.items()} if a.rtl else {}
    return dict(v,parent=row['digest'],seed_cpu=fee,construction=proposer,proof=proof,nodes=bdd,
           metrics=witness,map_cpu=cost,emitted=emitted,cpu=cpu()-t,graphs=len(pool),
           wall=time.monotonic()-start,peak=resource.getrusage(0).ru_maxrss)


def cpu_run(a,models,lib,setup):
    a.inputs=a.book
    a.out.mkdir(parents=True,exist_ok=True)
    m,c,net=models
    completed=[]
    for name,src in sources(a):
        t=cpu()
        rec,taps,certificate=processor(src)
        s=rec.subject
        vals=tuple(z.rule for z in s.modes)
        w=len(s.primary.word.c.result)
        trial,fee=prepare(vals,w,'free',lib,net)
        def render(b,tree):return complete(rec,taps,b,tree,a.motion)[0]
        pool,v=contest(trial,m,c,a,render)
        cfg=dict(setup,source=sha(src),motion=a.motion,boundary=sha(raw([rec.material(),taps])),
                certificate=certificate,program=v['seal'])
        v.update(cfg=cfg,name=name,metrics={},checks={},graphs=len(pool),seed_cpu=fee,construction=cpu()-t)
        f=a.out/(name+'.json')
        if f.exists():
            old=json.loads(f.read_bytes())
            require(raw(old['cfg'])==raw(cfg),'settings')
            v.update(metrics=old['metrics'],checks=old['checks'])
        write(f,v)
        print('prepared',name,w,len(pool),round(fee,3),round(cpu()-t,3),v['seal'],flush=True)
        for h,g in pool.items():
            text=rtl(s,g)
            if h not in v['checks']:
                try:q=dict(ok=True,symbolic=verify(s,g),text=sha(text))
                except (ValueError,ArithmeticError) as e:q=dict(ok=False,reason=str(e)[:100])
                v['checks'][h]=q
                write(f,v)
            if not v['checks'][h]['ok']:
                print('rejected',h,flush=True)
                continue
            require(v['checks'][h]['text']==sha(text),'render')
            if a.map and h not in v['metrics']:
                v['metrics'][h]=measure(text,s.top)
                write(f,v)
            y=v['metrics'].get(h,{})
            tags=[k+'.'+str(j) for k,l in v['offers'].items() for j,r in enumerate(l,1) if r['graph']==h]
            print(h[:12],g.score(),y.get('area'),y.get('slack'),*tags,flush=True)
        v.update(cpu=cpu()-t,peak=resource.getrusage(0).ru_maxrss)
        write(f,v)
        completed.append(name)
    require(sorted(completed)==sorted(a.only),'empty target')


def tally(v,key,z,stats):
    require(v['seal']==sha(raw([v['offers'],v['signatures']])),'choices changed')
    y=v[key]
    arms=v['offers']
    def area(t):
        m=y.get(t['graph'],{})
        return m['area'] if m.get('slack',-1)>=0 else math.inf
    values={k:min(map(area,l)) for k,l in arms.items()}
    reference=min(values[k] for k in ('fixed','standard') if k in arms)
    standard=area(arms['standard'][0])
    pure=values.get('pure',math.inf)
    z.update(n=1,eligible=math.isfinite(reference),pure=math.isfinite(pure),graphs=len(y),
      cpu=v['cpu'],proof=v['proof'],seed_cpu=v['seed_cpu'],late=sum(m.get('slack',0)<0 for m in y.values()),
      missing=v['graphs']-sum('area' in m for m in y.values()))
    for k,l in arms.items():
        q=stats[k]
        price=values[k]
        chosen=min(l,key=area)
        q.update(offers=len(l),cost=v['prices'].get(k,{}).get('cpu',0.),
             first_mixed=len(set(l[0]['program']))>1,first_valid=math.isfinite(area(l[0])),
             first_better=math.isfinite(standard) and area(l[0])<standard,
             invalid=not math.isfinite(price),accepted_mix=math.isfinite(price) and len(set(chosen['program']))>1)
        if math.isfinite(reference):
            q.update(win=price<reference,loss=price>reference,gain=max(0.,1.-price/reference))
            if math.isfinite(price):q.update(signed=1.-price/reference,paired=1)
        if math.isfinite(pure):
            q.update(improved=price<pure,worse=price>pure,pure_gain=max(0.,1.-price/pure))


def show(total,groups):
    for name,z in total.items():
        print(name,{k:round(x,3) for k,x in z.items()},flush=True)
        for k,t in groups[name].items():
            print(k,t['offers'],t['first_mixed'],t['first_better'],t['invalid'],t['accepted_mix'],
                 t['win'],t['loss'],round(100*t['gain']/z['n'],4),round(100*t['signed']/max(1,t['paired']),4),
                 t['improved'],t['worse'],round(100*t['pure_gain']/z['n'],4),round(t['cost'],3),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    model,meta=load(a.model)
    cold,second=load(a.model.with_name('initial.safetensors'))
    require(meta['cfg']==second['cfg'] and meta['training']['dataset']==second['training']['dataset'],
            'initial network')
    net=Generator(a.readout) if a.readout else None
    models=model,cold,net
    cfg=dict(engine=code(),instruments=stamp(),arms=a.arms,readout=net.meta if net else None,
         model=sha(a.model.read_bytes()),cold=sha(a.model.with_name('initial.safetensors').read_bytes()),
         proxy=a.map,emitted=a.rtl)
    if a.only:return cpu_run(a,models,lib,cfg)
    book=read(a.book)
    cfg['bank']=sha(raw(book))
    db=db_open(a.out,cfg)
    totals=defaultdict(Counter)
    groups=defaultdict(lambda:defaultdict(Counter))
    for i in range(a.start,a.end,a.stride):
        row=book['parts'][a.part][i]
        key=row['digest'],a.part,i
        v=lab.fetch(db,key)
        if not v:
            v=synthetic(row,models,lib,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'id')
        for k in ('metrics','emitted'):
            if v[k]:tally(v,k,totals[k],groups[k])
        if (i-a.start)//a.stride%8==0:
            print(i,v['graphs'],round(v['cpu'],3),flush=True)
            show(totals,groups)
            gc.collect()
    show(totals,groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out','model'):p.add_argument(k,type=Path)
    p.add_argument('--readout',type=Path)
    for k in ('map','rtl'):p.add_argument('--'+k,action='store_true')
    for k in ('only','arms'):p.add_argument('--'+k,nargs='+')
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    for k,v in dict(start=2244,end=2276,stride=1,motion='reverse').items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
