"""Self-generated intervention data on disjoint train parents.

Freeze a conditional cost network, generate an initial circuit and the
two suspected interacting substitutions, then measure all four vertices.
An analytical generator receives the same search and mapping budgets.
No result is used to decide which interventions to measure.
"""
from generate import (C,HERE,build,energy,proxy,predict,np,require,view,Path,sha,
                      inflate,ints,lru_cache,code as decoder)
from potential import (restore,code as potential,torch)
from interventions import (raw,config,load,specification,db_open,validate,edits,outcome,
                            Counter,json,zlib,cpu,time,resource,argparse,stamp,code as mapping)
from squares import contrasts,square,mapped
import math


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'probe.cpp').read_bytes()+
               (decoder()+potential()+mapping()).encode())


@lru_cache(None)
def library():
    ty=np.ctypeslib.ndpointer
    i=ty(dtype=np.int32,flags='C_CONTIGUOUS')
    d=ty(dtype=np.float64,flags='C_CONTIGUOUS')
    fn=C.CDLL(str(HERE/'_probe.so')).probe
    fn.argtypes=[C.c_int]*4+[i]*5+[d]*3+[i]+[C.c_int]*2+[i,i,d]
    fn.restype=C.c_int
    return fn


def witness(rec,factors,p,breadth=24,budget=4096):
    f=inflate(rec)
    f.plan(p)
    xx,ww,ss=[np.ascontiguousarray(x,np.float64) for x in factors]
    h=ww.shape[1]
    tags=ints(rec['classes'])
    require(xx.shape==(f.m,) and ww.shape==(f.m,h) and ss.shape==(len(f.dep),h)
           and tags.shape==(f.m,) and 1<=h<=32,'dimensions')
    require(1<=breadth<=128 and 1<=budget<=1000000,'budget')
    selected=np.full(4,-1,np.int32)
    stats=np.zeros(4,np.int32)
    values=np.zeros(4)
    n,m,k,*arrays=f.args()
    status=library()(n,m,k,h,*arrays,tags,xx,ww,ss,ints(p),breadth,budget,selected,stats,values)
    require(status==0 and stats[0]<=budget,'counterfactual call failed')
    counts=dict(zip(('calls','pivots','pairs','predicted'),stats.tolist(),strict=True))
    group={'local':p}
    if not counts['pairs']:return group,counts
    i,a,j,b=selected
    require(i!=j and p[i]!=a and p[j]!=b,'invalid move')
    u=p.copy();u[i]=a
    v=p.copy();v[j]=b
    joint=u.copy();joint[j]=b
    group.update(rise1=u,rise2=v,rise12=joint)
    actual=np.array([energy(rec,factors,x) for x in group.values()])
    require(np.allclose(actual,values,rtol=1.e-8,atol=1.e-8),'scalar replay disagreement')
    return group,dict(counts,chosen=selected.tolist(),charges=actual.tolist())


def identity(book,paths,a):
    costs={}
    nets={}
    for label,file in paths.items():
        model,meta=restore(file)
        cfg=meta['meta']['cfg']
        require(a.start>=cfg['limit'] or a.part=='selection','cannot revisit a fit parent')
        require(cfg['measure']=='mapped' and cfg['initial'] is None,'wrong initialization')
        costs[label]=dict(sha256=sha(file.read_bytes()),model=meta)
        nets[label]=model
    profile=dict(version=code(),manifest=sha(raw(book)),technology=stamp(),
                 start=a.start,end=a.end,part=a.part,budget=a.budget,breadth=a.breadth,nets=costs)
    return nets,profile


def designs(c,rec,nets,breadth,budget):
    f=inflate(rec)
    groups={}
    pool={sha(c.g.binary()):c.g}
    for name,actor in (dict(fixed=None)|nets).items():
        tick=cpu()
        factors=predict(actor,rec) if actor else proxy(rec)
        infer=cpu()-tick
        trajectory,walk=build(rec,factors,passes=5,steps=12,macro=False,pairs=False,limit=budget)
        plans,trace=witness(rec,factors,trajectory[-1],breadth,budget)
        arms={}
        for step,v in plans.items():
            graph,detail=c.realize(f.plan(v))
            pool[detail['digest']]=graph
            changed=np.flatnonzero(v!=rec['dp'])
            arms[step]=dict(detail,edits=[[int(i),int(v[i])] for i in changed])
        groups[name]=dict(arms=arms,walk=walk,trace=trace,proposal=cpu()-tick,model_cpu=infer)
    return groups,pool


def restore_graphs(row,c,rec,item):
    require(item['parent']==row['digest'] and item['anchor']==row['hash'] and
            item['signature']==c.signature(),'parent mismatch')
    graphs={item['anchor']:c.g}
    f=inflate(rec)
    for d in item['groups'].values():
        for v in d['arms'].values():
            g,report=c.realize(f.plan(edits(rec,v)))
            require(report=={k:x for k,x in v.items() if k!='edits'},'wrong graph')
            graphs[report['digest']]=g
    require(set(item['measurements'])==set(graphs),'wrong measurement')
    return graphs


def play(row,nets,a):
    tick=cpu()
    start=time.monotonic()
    c=config(row)
    rec=view(c)
    prepare=cpu()-tick
    groups,circuits=designs(c,rec,nets,a.breadth,a.budget)
    before=sha(raw({k:v['arms'] for k,v in groups.items()}))
    t=cpu()
    measured=outcome(circuits)
    return dict(parent=row['digest'],anchor=row['hash'],signature=c.signature(),groups=groups,
                measurements=measured,digest=before,prepare=prepare,mapping=cpu()-t,
                cpu=cpu()-tick,wall=time.monotonic()-start)


def summarize(r,totals):
    m=r['measurements']
    for key,actor in r['groups'].items():
        s=totals.setdefault(key,Counter())
        s.update(n=1,cpu=actor['proposal'],calls=actor['walk']['calls']+actor['trace']['calls'])
        sq=square(dict(arms=actor['arms'],measurements=m),'rise')
        if not sq:continue
        predicted=contrasts(actor['trace']['charges'])
        values=sq['mapped']
        if not all(values):continue
        diff=contrasts(values)
        s.update(squares=1,distinct=int(sq['distinct']==4),forecast=int(predicted['strict']),
                 confirmed=int(predicted['strict'] and diff['strict']),strict=int(diff['strict']),
                 weak=int(diff['weak']),delayed=int(diff['delayed']),both=int(diff['beneficial']),
                 beyond=int(diff['beyond']),gain=diff['gain'],credit=max(0.,diff['gain']))


def actor_args(names):
    models={}
    for entry in names:
        name,path=entry.split('=',1)
        require(name.isidentifier() and name!='fixed' and name not in models,'invalid ID')
        models[name]=Path(path)
    require(models,'need teacher')
    return models


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    nets,cfg=identity(book,actor_args(a.model),a)
    d=db_open(a.out,cfg)
    stats=Counter()
    totals={}
    print('frozen',sha(raw(cfg)),a.part,a.start,a.end)
    for j in range(a.start,a.end):
        if (j-a.start)%a.lanes!=a.lane:continue
        row=book['parts'][a.part][j]
        id=(row['digest'],a.part,j)
        q=d.execute('select item from attempts where parent=? and fold=? and idx=?',id).fetchone()
        if q:r=json.loads(zlib.decompress(q[0]))
        else:
            require(not a.audit,'missing result')
            r=play(row,nets,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*id,zlib.compress(raw(r))))
        require(r['digest']==sha(raw({k:v['arms'] for k,v in r['groups'].items()})),'changed action')
        if a.audit:
            c=config(row)
            rec=view(c)
            restore_graphs(row,c,rec,r)
            proposal,_=designs(c,rec,nets,a.breadth,a.budget)
            require(r['digest']==sha(raw({k:v['arms'] for k,v in proposal.items()})),'proposal drift')
        stats.update(n=1,graphs=len(r['measurements']),cpu=r['cpu'],mapping=r['mapping'],wall=r['wall'],
                failures=sum('error' in x for x in r['measurements'].values()))
        summarize(r,totals)
        if stats['n']<=2 or stats['n']%32==0:print(j,dict(stats),flush=True)
    print('result',dict(stats),resource.getrusage(0).ru_maxrss)
    for k,v in totals.items():print(k,dict(v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='+',required=True)
    p.add_argument('--part',choices=['train','selection'],default='train')
    p.add_argument('--audit',action='store_true')
    for k,v in dict(start=384,end=1511,breadth=24,budget=4096,lane=0,lanes=1).items():
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.start<a.end<=(1511 if a.part=='train' else 138) and 0<=a.lane<a.lanes,'bounds')
    main(a)

