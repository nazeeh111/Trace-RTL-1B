"""Intervene separately on the constructor, ranking signal and topology.

Every agent emits at most three complete programs before seeing any maps.
A shared subset is evaluated under full emitted RTL as a separate instrument.
The primary comparisons use one identical cell for all interval programs.
"""
from allocate import (Path,sha,raw,torch,require,Graph,load,np,random,math,lab,restore,
        read,library,algebra,base,reference,arm,Task,Relation,Bypass,record,score,
        HEADS,cpu,Counter,time,argparse,Agent,normalize,rebuild,code as planner)
from join_costs import (db_open,zlib,gc,json,resource,stamp)
from foldout import validate,outcome
from cpu_scan import processor,complete,verify,rtl,measure,sources,write
from adapt_word import programs
from collections import defaultdict
from types import SimpleNamespace


def code():return sha(Path(__file__).read_bytes()+planner().encode())


def agents(a):
    primary,h=load(a.model)
    initial,m=load(a.cold)
    require(h['cfg']==m['cfg'] and h['training']['dataset']==m['training']['dataset'],'different starting point')
    actors=dict(neural=Agent(primary,primary),depth=Agent(None,None),size=Agent(None,None,variant='size'),
       early=Agent(initial,initial),scramble=Agent(primary,primary,scramble=32339),
       rank_only=Agent(None,primary),emit_only=Agent(primary,None),
       geometry=Agent(None,primary,variant='random'),repair=Agent(primary,primary,slot='placed'))
    info=dict(neural=sha(a.model.read_bytes()),early=sha(a.cold.read_bytes()))
    for name,where,head in a.extra:
        require(name not in actors and head in HEADS,'control identity')
        net,cfg=load(Path(where))
        actors[name]=Agent(net,net,slot=head)
        info[name]=[sha(Path(where).read_bytes()),head]
    return actors,info


def cell(values,w,lib,style,k):
    t=algebra.contract(values,style,k,lib)
    roots=algebra.gate_seeds(t,[()]+[(i,) for i in range(len(algebra.GATES))],w,6)
    require(roots,'no conventional body')
    return min(roots,key=lambda p:p[1]['proxy'])


def construct(b,w,actors,a,render=None):
    g=render or (lambda q,t:q.graph(w,t))
    pool={}
    choices={}
    overhead={}
    for k,v in actors.items():
        items,price=v.submit(b,w,a.budget,a.limit,render)
        overhead[k]=price
        points=[]
        for graph,rec in items:
            h=rec['graph']
            require(h==sha(g(b,rebuild(w,rec['program'])).binary()),'nonreproducible proposed network')
            pool[h]=graph
            points.append(rec)
        choices[k]=points
    # A conventional technology developer could reasonably try all three
    # of these without any model, even with the smaller construction budget.
    fixed=[]
    for k in ('bk','linear','sk')[:a.limit]:
        tree=base(w-1,k)
        graph=g(b,tree)
        h=sha(graph.binary())
        pool[h]=graph
        fixed.append(dict(program=normalize(tree),graph=h,fixed=True))
    choices['standard']=fixed
    return pool,choices,overhead


def simulate(row,lib,actors,a):
    begin=cpu()
    start=time.monotonic()
    values=restore(row)
    w=row['width']
    style=arm(row)
    part,meta=cell(values,w,lib,style,a.encoding)
    pool,offers,costs=construct(part,w,actors,a)
    step=cpu()
    high=validate(values,w,pool)
    proof=cpu()-step
    instrument=cpu()
    witness=outcome(pool) if a.map else {}
    watch=cpu()
    emitted={h:measure(lab.verilog(g),'top') for h,g in pool.items()} if a.rtl else {}
    return dict(parent=row['digest'],width=w,control=style,action=meta,decisions=offers,costs=costs,
            nodes=high,proof=proof,metrics=witness,emitted=emitted,graphs=len(pool),cpu=cpu()-begin,
            wall=time.monotonic()-start,peak=resource.getrusage(0).ru_maxrss,proxy_cpu=watch-instrument,
            rtl_cpu=cpu()-watch,seal=sha(raw(offers)))


def count(v,k,total,arms):
    require(v['seal']==sha(raw(v['decisions'])),'receipt')
    metrics=v[k]
    total.update(n=1,cpu=v['cpu'],graphs=len(metrics),proof=v['proof'],
        missing=sum('area' not in t for t in metrics.values()),late=sum(t.get('slack',0)<0 for t in metrics.values()))
    def area(items):
        best=math.inf
        for r in items:
            t=metrics[r['graph']]
            if t.get('slack',-1)>=0:best=min(best,t['area'])
        return best
    picks=v['decisions']
    first=area(picks['standard'][:1])
    best=area(picks['standard'])
    if not math.isfinite(best):return
    total.update(clean=1,root=math.isfinite(first))
    for key,options in picks.items():
        row=arms.setdefault(key,Counter())
        before=area(options[:1])
        after=area(options)
        row.update(generated=sum('jump' in t['program'] for t in options))
        if math.isfinite(first):
            row.update(start_win=int(before<first),start_saved=max(0.,1-before/first))
        if not math.isfinite(after):
            row['late']+=1
            continue
        row.update(valid=1,win=after<best,loss=after>best,gain=max(0.,1-after/best),net=1.-after/best)
        if key in v['costs']:row.update(cpu=v['costs'][key]['cpu'])


def show(stats,results):
    for k,z in stats.items():
        print(k,{key:round(x,4) for key,x in z.items()},flush=True)
        for name,r in results[k].items():
            print(name,r['valid'],r['generated'],r['start_win'],round(r['start_saved']*100/z['n'],4),
                 r['win'],r['loss'],round(100*r['gain']/z['n'],4),round(100*r['net']/max(1,r['valid']),4),
                 round(r['cpu'],4),flush=True)


def processor_run(a,actors,ident,lib):
    a.inputs=a.book
    a.out.mkdir(exist_ok=True,parents=True)
    for key,src in sources(a):
        begin=cpu()
        rec,taps,proof=processor(src)
        subject=rec.subject
        w=len(subject.primary.word.c.result)
        body,meta=cell(tuple(t.rule for t in subject.modes),w,lib,a.style,a.encoding)
        def render(b,tree):return complete(rec,taps,b,tree,a.motion)[0]
        pool,choices,overhead=construct(body,w,actors,a,render)
        info=dict(ident,source=sha(src),profile=sha(raw([rec.material(),taps])),proof=proof,
                  encoding=a.encoding,style=a.style,motion=a.motion)
        path=a.out/(key+'.json')
        v=dict(settings=info,meta=meta,decisions=choices,costs=overhead,checks={},metrics={},
             seal=sha(raw(choices)),prepare=cpu()-begin)
        if path.is_file():
            old=json.loads(path.read_bytes())
            require(raw(old['settings'])==raw(info) and old['seal']==v['seal'],'arm changed')
            v.update(checks=old['checks'],metrics=old['metrics'])
        write(path,v)
        for h,g in pool.items():
            text=rtl(subject,g)
            if h not in v['checks']:
                try:t=dict(result=verify(subject,g),rtl=sha(text),valid=True)
                except (ValueError,ArithmeticError) as e:t=dict(valid=False,reason=str(e)[:130])
                v['checks'][h]=t
                write(path,v)
            if not v['checks'][h]['valid']:continue
            require(sha(text)==v['checks'][h]['rtl'],'different text')
            if a.map and h not in v['metrics']:
                v['metrics'][h]=measure(text,subject.top)
                write(path,v)
            m=v['metrics'].get(h,{})
            tags=[k+'.'+str(i+1) for k,items in choices.items() for i,x in enumerate(items) if x['graph']==h]
            print(key,h[:12],g.score(),m.get('area'),m.get('slack'),*tags,flush=True)
        v.update(cpu=cpu()-begin,peak=resource.getrusage(0).ru_maxrss)
        write(path,v)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(1<=a.limit<=3 and 6<=a.budget<=40,'limits')
    lib=library()
    actors,ids=agents(a)
    ident=dict(engine=code(),controls=ids,limit=a.limit,budget=a.budget,encoding=a.encoding,
             technology=stamp(),proxy=a.map,rtl=a.rtl)
    if a.only:return processor_run(a,actors,ident,lib)
    book=read(a.book)
    ident.update(bank=sha(raw(book)))
    db=db_open(a.out,ident)
    stats=defaultdict(Counter)
    measurements=defaultdict(dict)
    for i in range(a.start,a.end,a.stride):
        r=book['parts'][a.part][i]
        key=r['digest'],a.part,i
        v=lab.fetch(db,key)
        if not v:
            v=simulate(r,lib,actors,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'changed parent')
        for t in ('metrics','emitted'):
            if v[t]:count(v,t,stats[t],measurements[t])
        if (i-a.start)//a.stride%8==0:
            print(i,v['graphs'],round(v['cpu'],4),flush=True)
            show(stats,measurements)
            gc.collect()
    show(stats,measurements)
    print('peak',resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out','model','cold'):p.add_argument(k,type=Path)
    for k in ('map','rtl'):p.add_argument('--'+k,action='store_true')
    p.add_argument('--extra',action='append',nargs=3,default=[])
    p.add_argument('--part',default='train',choices=['train','selection','transfer'])
    p.add_argument('--only',nargs='+')
    for k,v in dict(start=2160,end=2176,stride=1,limit=3,budget=12,style='free',motion='reverse',
              encoding=2).items():p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
