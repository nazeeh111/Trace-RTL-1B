"""Synthesize new paths and compare them against the strongest static controls.

The neural program sees a parallel core, a transport core and isolated
switch planes. It must commit to an ordered assignment without seeing the
resulting circuit. Classical arms can build and score their entire grid.
The worker merges identical submissions only after every decision is fixed.
"""
from trellis import (np,torch,Path,math,Counter,require,load,sha,raw,cpu,time,resource,random,
                     json,predict,argparse,code as policy)
from geometry import structure
from consequences_bus import (circuit,Assembly,methods,library,read,db_open,zlib,fetch,
                       stamp,specification,gc,outcome,grids)
from additional_bus import witness,cec
from cpu_lane import (sources,module,operator,discover,combine,verify,measure,rtl,write)
from dataclasses import asdict


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def actors(pairs):
    nets={}
    setup={}
    for k,path in pairs:
        require(k not in nets and k.isidentifier(),'invalid name')
        path=Path(path)
        net,m=load(path)
        setup[k]=dict(hash=sha(path.read_bytes()),precision=m['precision'],epoch=m['training']['epoch'])
        nets[k]=net
    return nets,setup


def candidates(d,par,flow,models,limit=3,full=False,force=None):
    main=['reverse0','rotate1.'+str((d.k+1)//2)]
    table={k:t for k,t in methods(d.k) if k in main or full}
    t=cpu()
    q=structure('',d,par,flow,table)
    fees={'context':dict(cpu=cpu()-t)}
    lists={}
    for name,net in models.items():
        t=cpu()
        result,state=predict(net,q,table,limit)
        lists[name]=[(p.net,p.order) for p in result]
        fees[name]=dict(cpu=cpu()-t,rows=list(map(asdict,result)),**state)
        if force==name:
            t=cpu()
            result,state=predict(net,q,table,limit,True)
            lists['serial']=[(p.net,p.order) for p in result]
            fees['serial']=dict(cpu=cpu()-t,rows=list(map(asdict,result)),**state)
    t=cpu()
    n=len(flow.sites)
    options={}
    for k,net in table.items():
        options[k,'direct']=()
        options.update({(k,j):steps for j,steps in grids(n,net.depth())})
    area=[]
    delay=[]
    for (k,key),order in options.items():
        g=(flow if order else par).graph(table[k],order)
        a,h=g.score()
        area.append((a,h,k,order))
        delay.append((a*(1+max(0,h/34.-1.)),h,k,order))
    fees['classical']=dict(cpu=cpu()-t,constructed=len(options))
    lists['small']=[(k,v) for a,h,k,v in sorted(area)[:limit]]
    lists['shallow']=[(k,v) for a,h,k,v in sorted(delay)[:limit]]
    r,s=main
    for name,order in [('parallel',[(s,'direct'),(r,'direct')]),
                       ('fixed',[(s,'direct'),(r,'direct'),(s,'inside')]),
                       ('insert',[(s,'inside'),(s,'in'),(s,'out')]),
                       ('stagger',[(r,'stairs'),(s,'stairs'),(s,'center')])]:
        lists[name]=[(k,options.get((k,j),options[k,'in'])) for k,j in order[:limit]]
    require(set(lists)-set(models)=={'small','shallow','parallel','fixed','insert','stagger'}
            |({'serial'} if force else set()),'ambiguous program name')
    return table,lists,fees


def descriptors(d,par,flow,models,a,rec=None):
    table,lists,fees=candidates(d,par,flow,models,a.limit,a.full,a.force)
    choices={}
    unique={}
    pool={}
    for name,items in lists.items():
        trace=[]
        for k,v in items:
            key=k,v
            if key not in unique:
                b=flow if v else par
                g,aliases=combine(rec,b,table[k],v) if rec else (b.graph(table[k],v),[])
                h=sha(g.binary())
                pool[h]=g
                unique[key]=dict(net=k,order=v,graph=h,score=g.score(),aliases=aliases,core=b.identity)
            trace.append(unique[key])
        choices[name]=trace
    return choices,fees,pool


def trial(row,models,a,lib):
    t=cpu()
    start=time.monotonic()
    d,method,tree,par,flow=circuit(row,lib)
    choices,fees,pool=descriptors(d,par,flow,models,a)
    before=cpu()
    checks=cec(witness(d),pool)
    valid={h:g for h,g in pool.items() if checks[h]['checked']=='proved'}
    post=cpu()
    metrics=outcome(valid) if a.map else {}
    return dict(parent=row['digest'],method=method,width=d.w,tree=tree,sites=len(flow.sites),
          decisions=choices,seal=sha(raw(choices)),fees=fees,checks=checks,metrics=metrics,
          prepare=before-t,proof=post-before,implementation=cpu()-post,cpu=cpu()-t,
          wall=time.monotonic()-start,peak=resource.getrusage(0).ru_maxrss)


def tally(v,state,totals):
    metrics=v['metrics']
    z=state
    z.update(parents=1,cpu=v['cpu'],proof=v['proof'],graphs=len(v['checks']),
             rejected=sum(r['checked']!='proved' for r in v['checks'].values()),
             late=sum(r.get('slack',0.)<0 for r in metrics.values()),
             failures=sum('area' not in r for r in metrics.values()))
    if not metrics:return
    def area(r):
        y=metrics.get(r['graph'],{})
        return y['area'] if 'area' in y and y['slack']>=0. else math.inf
    direct=min(map(area,v['decisions']['parallel']))
    if math.isfinite(direct):z['eligible']+=1
    for name,items in v['decisions'].items():
        counter=totals.setdefault(name,Counter())
        initial=area(items[0])
        chosen=min(map(area,items))
        order=items[0]['order']
        counter.update(inserts=int(bool(order)),mixed=int(len(set(order))>1),
                      computed=v['fees'].get(name,v['fees']['classical'] if name in
                                    ('small','shallow') else {}).get('cpu',0))
        for key,value in (('first',initial),('best',chosen)):
            if not math.isfinite(value):counter[key+'_infeasible']+=1
            elif not math.isfinite(direct):counter[key+'_rescue']+=1
            else:
                delta=100.*(1.-value/direct)
                counter[key+'_paired']+=1
                counter[key+'_win']+=int(delta>0)
                counter[key+'_gain']+=max(0.,delta)
                counter[key+'_signed']+=delta


def display(state,totals):
    print({k:round(x,3) for k,x in state.items()},flush=True)
    for k,u in totals.items():
        print(k,u['inserts'],u['mixed'],*(x for j in ('first','best') for x in
            [u[j+'_infeasible'],u[j+'_rescue'],u[j+'_win'],round(u[j+'_gain']/state['parents'],4),
             round(u[j+'_signed']/max(1,u[j+'_paired']),4)]),round(u['computed'],4),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(1<=a.limit<=3 and (not a.force or a.force in dict(a.weights)),'submissions')
    models,setup=actors(a.weights)
    settings=dict(engine=code(),models=setup,technology=stamp() if a.map else None,limit=a.limit,
                  full=a.full,force=a.force)
    lib=library()
    if a.only:
        a.inputs=a.book
        a.out.mkdir(exist_ok=True,parents=True)
        for name,source in sources(a):
            try:processor(name,source,a,settings,models,lib)
            except (StopIteration,ValueError,ArithmeticError) as e:
                print(name,'unavailable',type(e).__name__,str(e)[:120],flush=True)
                if a.strict:raise
        return
    book=read(a.book)
    settings.update(data=sha(raw(book)))
    bank=db_open(a.out,settings)
    z=Counter()
    totals={}
    for i in range(a.start,a.end,a.stride):
        row=book['parts'][a.part][i]
        key=row['digest'],a.part,i
        v=fetch(bank,key)
        if not v:
            v=trial(row,models,a,lib)
            with bank:bank.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
            gc.collect()
        require(v['parent']==key[0] and v['seal']==sha(raw(v['decisions'])),'receipt changed')
        tally(v,z,totals)
        if z['parents']<=2 or z['parents']%8==0:display(z,totals)
    display(z,totals)


def processor(name,source,a,settings,models,lib):
    t=cpu()
    wall=time.monotonic()
    top,mod=module(source)
    rec,proof=next(discover(top,mod))
    d=operator(rec)
    par=Assembly.synth(d,lib,a.style,False,a.tree)
    flow=Assembly.synth(d,lib,a.style,True,a.tree)
    decisions,fees,pool=descriptors(d,par,flow,models,a,rec)
    cfg=dict(settings,source=sha(source),style=a.style,tree=a.tree,contract=proof,
             identity=sha(raw(rec.material())),seal=sha(raw(decisions)))
    file=a.out/(name+'.json')
    r=dict(cfg=cfg,decisions=decisions,fees=fees,metrics={},checks={},history=[])
    if file.is_file():
        old=json.loads(file.read_bytes())
        require(raw(old['cfg'])==raw(cfg) and raw(old['decisions'])==raw(decisions),'stale CPU run')
        for k in ('metrics','checks','history'):r[k]=old[k]
    r['history'].append({})
    def checkpoint():
        r['history'][-1].update(cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
        write(file,r)
    checkpoint()
    for h,g in pool.items():
        if h not in r['checks']:
            before=cpu()
            try:
                evidence=verify(rec.subject,g)
                result=dict(checked='proved',proof=evidence,rtl=sha(rtl(rec.subject,g)))
            except (ArithmeticError,ValueError) as exc:
                result=dict(checked='rejected',reason=str(exc)[:128])
            r['checks'][h]=dict(result,cpu=cpu()-before)
            checkpoint()
        if r['checks'][h]['checked']!='proved':continue
        if a.map and h not in r['metrics']:
            text=rtl(rec.subject,g)
            require(sha(text)==r['checks'][h]['rtl'],'changed shell')
            r['metrics'][h]=measure(text,top)
            checkpoint()
        m=r['metrics'].get(h,{})
        print(name,h[:10],g.score(),m.get('area'),m.get('slack'),flush=True)
    for method,items in decisions.items():
        print(method,[(x['net'],x['order'],x['graph'][:10]) for x in items],flush=True)
    checkpoint()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--part',default='selection',choices=('train','selection','transfer'))
    p.add_argument('--weights',action='append',nargs=2,metavar=('METHOD','PATH'),required=True)
    p.add_argument('--force')
    p.add_argument('--only',nargs='+')
    p.add_argument('--style',default='k2')
    p.add_argument('--tree',default='bk')
    for k in ('full','map','strict'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(start=0,end=64,stride=1,limit=3).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

