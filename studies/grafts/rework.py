"""Replay independently decoded actions, replacing only output completion.

Do not show a measurement to any generator or ranker. Use the identical
timing screen for both old and new proposals. A candidate that loses
all generated data-lane gates is marked explicitly in the trace.
"""
from rebind import (Path,cpu,read,raw,sha,restore,library,stamp,Counter,time,resource,require,
      db_open,fetch,zlib,validate,outcome,argparse,gc,json,torch,Extended,compile_queries,entries,
      material,composition,parts,stitch,cycle,expense,code as interpreter,base)


def code():return sha(Path(__file__).read_bytes()+interpreter().encode())


def proposals(q,decoded,w,lib,rounds=True):
    beams={k:[] for k in (('baseline','cover','rebind','replace') if rounds else
                        ('baseline','cover','rebind'))}
    z=Counter()
    seen=set()
    def add(action,b,meta,pair):
        core=set().union(*(parts(h) for h in pair))
        final=set().union(*(parts(h) for h in b.cols))
        active=sum(e[0] in ('and','or','mux','xor') for e in core&final)
        atoms=expense(b.cols)
        note=dict(**meta,identity=sha(raw([b.cols,b.initial,b.enable,b.terminal,b.encoding,b.decoder.state()])),
                  price=composition(b,w),retained=active,logic=atoms)
        beams[action].append((b,note))
    for j,x in enumerate(q):
        d=x.demand
        for r,solution in enumerate(decoded[x.id]['candidates']):
            pair=material(x.atoms,solution,d.rel.m)
            key=d.law,d.decoder,d.omitted,d.phase,pair
            if key in seen:continue
            seen.add(key)
            meta=dict(query=x.id,instance=j,rank=r,law=d.law,decoder=d.decoder,missing=d.omitted)
            b,info=d.finish(pair)
            add('baseline',b,dict(meta,analysis=info),pair)
            c,summary=stitch(d,pair,lib,False)
            add('cover',c,dict(meta,analysis=summary),pair)
            f,note=stitch(d,pair,lib,True)
            add('rebind',f,dict(meta,analysis=note),pair)
            z.update(cells=1,changes=int(f.cols!=b.cols),hidden=int(note['invented']>0))
            if rounds:
                y,v=cycle(d,f,lib)
                z.update(new=int(y.cols!=f.cols),edits=len(v))
                add('replace',y,dict(meta,analysis=note,edits=v),pair)
    selected={}
    for k,options in beams.items():
        if not options:continue
        selected[k]=min(options,key=lambda v:v[1]['price'])
        selected[k+'_size']=min(options,key=lambda v:v[0].graph(w,'bk').score())
    return selected,dict(z)


def run_one(row,source,cfg,lib,a):
    t=cpu()
    now=time.monotonic()
    require(row['digest']==source['parent'] and source['seal']==sha(raw([source['controls'],
        source['decisions'],source['decoder']['out']])),'changed source')
    w=row['width']
    values=restore(row)
    ctx=Extended.make(values,w,lib)
    setup=source['setup']
    questions=list(compile_queries(ctx,setup['nominations'],cfg['inputs'],cfg['questions']))
    require(len(questions)==setup['instances'] and list(dict.fromkeys(t.id for t in questions))
             ==setup['requests'],'different projections')
    offers,stats=proposals(questions,source['decoder']['out'],w,lib,not a.skip)
    items={}
    pool={}
    for k,(b,note) in offers.items():
        g=b.graph(w,'bk')
        h=sha(g.binary())
        items[k]=dict(note=note,graph=h,score=g.score())
        pool[h]=g
    for k,l in [('baseline','shared'),('baseline_size','shared_small')]:
        want=source['decisions'].get(l)
        require(items.get(k,{}).get('graph')==(want or {}).get('graph'),'baseline did not reproduce')
    before=cpu()
    high=validate(values,w,pool)
    proof=cpu()-before
    new={h:g for h,g in pool.items() if h not in source['metrics']}
    records=outcome(new) if a.map else {}
    return dict(parent=source['parent'],source=sha(raw(source)),decisions=items,seal=sha(raw(items)),
            stats=stats,metrics=records,nodes=high,graphs=len(pool),proof=proof,cpu=cpu()-t,
            wall=time.monotonic()-now,peak=resource.getrusage(0).ru_maxrss)


def assess(v,s,z,report):
    require(v['source']==sha(raw(s)) and sha(raw(v['decisions']))==v['seal'],'result identity')
    measured=s['metrics']|v['metrics']
    def area(x):
        if not x:return None
        if not v['metrics'] and x['graph'] not in measured:return None
        m=measured[x['graph']]
        if m.get('slack',-1)>=0:return m['area']
    baseline=area(s['decisions'].get('shared'))
    seed=area(s['decisions'].get('seed'))
    ref=[area(x) for x in s['controls'].values()]
    z.update(n=1,cpu=v['cpu'],proof=v['proof'],graphs=v['graphs'],**v['stats'],
        mapped=len(v['metrics']),late=sum(m.get('slack',0)<0 for m in v['metrics'].values()),
        errors=sum('area' not in r for r in v['metrics'].values()))
    if not all(ref):return
    z['eligible']+=1
    for k,x in v['decisions'].items():
        t=area(x)
        if not t:continue
        bins=report.setdefault(k,Counter())
        delta=100*(1-t/min(ref))
        bins.update(n=1,hit=int(delta>0),signed=delta,gain=max(0,delta),retained=x['note']['retained'],
                      erased=int(not x['note']['retained']))
        for j,r in [('old',baseline),('seed',seed)]:
            if r:
                bins.update({j:1,j+'_win':int(t<r),j+'_lose':int(t>r),j+'_extra':100*(1-t/r)})


def show(z,arms):
    print({k:round(x,3) for k,x in z.items()},flush=True)
    for k,x in arms.items():
        print(k,x['n'],x['hit'],round(x['signed']/x['n'],3),round(x['gain']/z['n'],3),
                x['retained'],x['erased'],*[v for j in ('old','seed') for v in (
                x[j+'_win'],x[j+'_lose'],round(x[j+'_extra']/max(x[j],1),3))],flush=True)


def run(a):
    torch.set_num_threads(1)
    b=read(a.book)
    lib=library()
    d=db_open(a.previous)
    cfg=json.loads(d.execute('select config from header').fetchone()[0])
    require(cfg['engine']==base() and cfg['data']==sha(raw(b)) and cfg['settings']['tree']=='bk'
         and cfg['technology']==stamp(),'prior controls')
    bank=db_open(a.out,dict(code=code(),prior=cfg,skip=a.skip,maps=a.map))
    z=Counter()
    report={}
    for i in range(a.start,a.end):
        row=b['parts'][a.part][i]
        key=row['digest'],a.part,i
        s=fetch(d,key)
        if s is None:
            if a.prefix:break
            raise ValueError('missing original')
        v=fetch(bank,key)
        if not v:
            v=run_one(row,s,cfg['settings'],lib,a)
            with bank:bank.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        assess(v,s,z,report)
        if z['n']<=2 or z['n']%8==0:
            show(z,report)
            gc.collect()
    show(z,report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','previous','out'):p.add_argument(k,type=Path)
    p.add_argument('--part',default='train',choices=['train','selection','transfer'])
    for k in ('map','skip','prefix'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(start=1472,end=1488).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

