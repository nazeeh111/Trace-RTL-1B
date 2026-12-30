"""Measure paired removal and reconstruction against the untouched seed.

Only predeclared training/selection ranges are consulted. All requests
carry an input identity and all retained replies carry their programs.
"""
from sockets import (sha,raw,json,read,Counter,db_open,fetch,zlib,Path,torch,Cell,Extended,composition,
     initial,context,schedule,runner,shell,coordinates,cpu,time,gc,resource,worker,require,np,
     validate,reference,outcome,all_codes,arm,stamp,candidates,STUDIES,code as generator)


def code():return sha(Path(__file__).read_bytes()+generator().encode())


def unique(rows,limit,measure=schedule):
    # Round-robin over holes in score order before revisiting a hole.
    ordered={}
    for r in sorted(rows,key=measure,reverse=True):
        ordered.setdefault(r.cut.pair,[]).append(r)
    asked={}
    for turn in range(max(map(len,ordered.values()),default=0)):
        for pool in ordered.values():
            if turn>=len(pool):continue
            r=pool[turn]
            if r.id in asked:continue
            asked[r.id]=r
            if len(asked)==limit:return list(asked.values())
    return list(asked.values())


def ask(c,a):
    return list(candidates(c,a.exact,a.inputs,tuple(a.styles)))


def generate(q,reply,source,w):
    decoded=[]
    seen=set()
    for i,r in enumerate(q):
        for j,sol in enumerate(reply['out'][r.id]['candidates']):
            block=r.finish(sol)
            sig=coordinates(block)
            if sig in seen or sig==source:continue
            seen.add(sig)
            desc=dict(query=i,slot=j,scheme=r.scheme,id=r.id,seal=sig,fresh=r.cost,price=r.cut.price,
                    pair=r.cut.pair,alphabet=r.alphabet,gates=len(sol['gates']))
            decoded.append((block,desc))
    return decoded


def example(row,lib,brain,solve,a,ranking=None):
    t0=cpu()
    t=time.monotonic()
    values,ctx,starts,records=context(row,brain,lib,a.seed,a.budget)
    record=dict(parent=row['digest'],orders=records,width=row['width'],n=len(starts))
    if not starts:return dict(**record,cpu=cpu()-t0,wall=time.monotonic()-t)
    seed,descr=starts[0]
    original=seed
    cell=Cell.from_design(ctx,seed,descr)
    seed=cell.bind((),())
    source=coordinates(seed)
    w=row['width']
    pool=ask(cell,a)
    if ranking:
        queries=ranking(pool,w,a)
    else:queries=unique(pool,a.questions)
    request={v.id:v.task for v in queries}
    record.update(source=source,price=cell.net.price(),depth=cell.net.timing(),steps=len(cell.net.rows),
          proposals=len(pool),nominees=len({r.id for r in pool}),
          questions=[dict(tag=r.id,pair=r.cut.pair,kind=r.scheme) for r in queries],prepare=cpu()-t0)
    if a.archive:record['tasks']=request
    answer=solve(request) if request else dict(cpu=0.,out={})
    require(set(answer['out'])==set(request),'missing answer')
    issued=generate(queries,answer,source,w)
    graphs={}
    def emit(b,note):
        g=b.graph(w,a.tree)
        h=sha(g.binary())
        graphs[h]=g
        return dict(graph=h,score=g.score(),note=note)
    choices=[(seed,dict(from_seed=True)),*issued]
    proposals=[emit(*t) for t in choices]
    controls={k:emit(b,None) for k,b in all_codes(values,w,arm(row),lib)} if a.controls else {}
    controls['raw']=emit(original,None)
    # Every generated graph pays for the semantic check, even the ones
    # that turn out to have no chance of deployment.
    u=cpu()
    nodes=validate(values,w,graphs)
    proof=cpu()-u
    def submit(rank):return min(rank,key=lambda j:(*proposals[j]['score'],j))
    at=submit(range(len(proposals)))
    best=submit(range(1,len(proposals))) if issued else None
    focus={p['graph'] for p in controls.values()}|{proposals[0]['graph']}
    for j in (best,1):
        if j is not None and j<len(proposals):focus.add(proposals[j]['graph'])
    if a.full:focus=set(graphs)
    actual=outcome({k:g for k,g in graphs.items() if k in focus}) if a.map else {}
    return dict(**record,reply=answer,decisions=proposals,baseline=controls,at=at,alternative=best,
            proof=proof,nodes=nodes,graphs=len(graphs),metrics=actual,
            cpu=cpu()-t0+answer['cpu'],wall=time.monotonic()-t,
            peak=resource.getrusage(0).ru_maxrss)


def tally(v,z):
    z.update(n=1,cpu=v['cpu'])
    if not v['n']:return
    proposals=v['decisions']
    reply=v['reply']
    z.update(cells=1,questions=len(v['questions']),generated=len(proposals)-1,
             inference=reply['cpu'],proof=v['proof'],graphs=v['graphs'],maps=len(v['metrics']),
             solved=sum(bool(t['candidates']) for t in reply['out'].values()))
    before=proposals[0]
    after=proposals[v['at']]
    b,a=before['score'][0],after['score'][0]
    z.update(better=a<b,changed=before['graph']!=after['graph'],mean=100*(1.-a/b))
    m=v['metrics']
    if not m:return
    def area(y):
        x=m.get(y['graph'],{})
        return x['area'] if x.get('slack',-1)>=0 else None
    origin=area(before)
    raw=area(v['baseline']['raw'])
    if not origin or not raw:return
    z['normalized']+=raw!=origin
    origin=min(origin,raw)
    z['eligible']+=1
    for label,choice in (('pick',after),('first',proposals[1] if len(proposals)>1 else before)):
        p=area(choice)
        z[label+'_late']+=p is None
        if p is not None:
            z.update({label+'_win':p<origin,label+'_lost':p>origin,label+'_signed':100*(1-p/origin),
                 label+'_gain':max(0.,100*(1-p/origin))})
    if all(x['graph'] in m for x in proposals):
        cost=min(y for x in proposals if (y:=area(x)))
        z.update(best=cost<origin,ceiling=100*(1-cost/origin))


def display(n,z):
    ordered='n cells questions solved generated graphs maps better changed mean eligible pick_win pick_lost pick_late pick_signed pick_gain first_win first_lost first_late first_signed first_gain best ceiling inference proof cpu'
    print(n,' '.join(k+'='+str(round(z[k]/(z['n'] if k.endswith(('gain','mean','signed','ceiling')) else 1),4)) for k in ordered.split() if k in z),flush=True)


def run(a):
    book,brain,lib=runner(a)
    with worker(a) as (hello,solve):
        options={k:v for k,v in vars(a).items() if k not in
               ('file','book','out','start','end','step','shards','part','model')}
        cfg=dict(generator=code(),model=None if a.fixed else brain.meta,policy=hello['cfg'],
                 options=options,data=sha(raw(book)),mapping=stamp() if a.map else None)
        print(sha(raw(cfg)),hello['setup'],flush=True)
        db=db_open(a.out,cfg)
        z=Counter()
        for j in range(a.start,a.end,a.step):
            r=book['parts'][a.part][j]
            key=r['digest'],a.part,j
            val=fetch(db,key)
            if val is None:
                val=example(r,lib,brain,solve,a)
                with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(val),5)))
            require(val['parent']==r['digest'],'changed parent')
            tally(val,z)
            if z['n']<=2 or z['n']%8==0:display(j,z)
            if z['n']%16==0:gc.collect()
        display('total',z)


def options():
    p=shell(__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('writer',choices=['current','off','permuted','parent','sweep','contract'])
    p.add_argument('--file',type=Path,default=STUDIES/'liveness/results/v3')
    p.add_argument('--shards',type=Path)
    for k in ('map','full','controls','exact','archive'):p.add_argument('--'+k,action='store_true')
    p.add_argument('--styles',nargs='+',default=['compact','existing','cheap','pure','hot'])
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    p.add_argument('--tree',default='bk')
    p.set_defaults(precision='int8')
    for k,v in dict(beam=3,limit=8,extra=0,cache=96,questions=24).items():p.add_argument('--'+k,type=int,default=v)
    return p


if __name__=='__main__':run(options().parse_args())
