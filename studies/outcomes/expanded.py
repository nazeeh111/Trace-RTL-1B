"""Independent continuation challenges on exactly the decoder questions.

Count solver calls, expansions, emitted circuits, mapped area and CPU
separately. Compression of the candidate set is part of each algorithm.
A solver may be faster even when it examines more states. Preserve the
original decoder report, including its own frozen evaluation code hash.
"""
from trial import (sys,Path,check,sha,raw,json,np,Counter,defaultdict,resource,sqlite3,
        argparse,os,cpu,freeze,read,create,commit,tools,task,checked_source,sample,update,
        outcome,SimpleNamespace,code as reference)
from proposals import collect,STUDY,Problem,Solution
sys.path.insert(0,str(STUDY/'grafts'))
from widebeam import generation,code as classical
import gzip


def code():return sha(Path(__file__).read_bytes()+(classical()+reference()).encode())


def wide(issues,width,keys):
    groups=defaultdict(list)
    for i,(p,limit) in enumerate(issues):
        groups[len(p.inputs),limit].append((i,p))
    pools=[[] for _ in issues]
    stats=Counter(queries=len(issues))
    for (n,horizon),block in sorted(groups.items()):
        for mode in keys:
            stream=generation([p for _,p in block],horizon,width,mode)
            for (j,p),(z,c) in zip(block,stream,strict=True):
                stats.update(calls=1,expanded=c[0],scored=c[1])
                if z is not None and z not in pools[j]:pools[j].append(z.verify(p))
    stats.update(solved=sum(map(bool,pools)),plans=sum(map(len,pools)))
    return pools,dict(stats)


def one(i,items,a,solver):
    t=cpu()
    issues=[(task(v)[1],a.limit) for v in items]
    offers,stats=solver(issues)
    elapsed=cpu()-t
    rows,measure,mapping=collect(issues,offers,items,a.widths,a)
    return dict(i=i,rows=rows,metrics=measure,stats=stats,map_s=mapping,search_s=elapsed,cpu=cpu()-t)


def run(a,engine,metadata,solver):
    freeze()
    t=cpu()
    d,cfg=checked_source(a.source)
    settings=dict(start=1024,stop=1216,take=a.take,seed=a.seed,limit=10,batch=48,
                  widths=[1,4],top=256,distinct=0)
    check(1<=a.take<=100,'bad number of questions')
    spec=dict(code=engine,metadata=metadata,settings=settings,tools=tools(),source=cfg)
    dest=create(a.out,spec)
    counts=Counter()
    options=SimpleNamespace(**settings)
    print('run',sha(raw(spec)),round(cpu()-t,5),flush=True)
    for i in range(options.start,options.stop,8):
        items=sample(d,i,a.take,a.seed)
        r=read(dest,i)
        if r is None:
            r=one(i,items,options,solver)
            commit(dest,i,r)
        check(r['i']==i and raw([j['profile'] for j in r['rows']])==raw(items),'changed questions')
        update(counts,r)
        counts.update({k:v for k,v in r['stats'].items() if k in ('calls','scored')})
        print(i,{k:round(v,6) for k,v in counts.items()},round(cpu()-t,4),
              resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(counts),flush=True)


def load(path,versions):
    con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    spec=json.loads(con.execute('select stamp from settings where i=0').fetchone()[0])
    s=spec['settings']
    check(spec['code'] in versions and s['limit']==10 and s['widths']==[1,4],'incompatible engine')
    shared={**spec,'code':None,'metadata':None,'settings':{k:s[k] for k in
                 ('start','stop','seed','take','limit','batch','widths','top','distinct')}}
    data={}
    cost=Counter()
    for i in range(s['start'],s['stop'],8):
        r=read(con,i)
        check(r is not None and r['i']==i,'missing group')
        update(cost,r)
        cost.update({k:v for k,v in r['stats'].items() if k in ('calls','scored')})
        for j,item in enumerate(r['rows']):
            key=sha(raw(item['profile'][:2]))
            check(key not in data,'repeated query')
            data[key]=dict(group=i,index=j,actions=outcome(r,item))
    con.close()
    return shared,dict(spec=spec,cost=dict(cost),rows=data)


def contrast(base,data):
    check(list(base)==list(data),'mismatched tasks')
    c=Counter()
    for k,v in base.items():
        a=v['actions']
        b=data[k]['actions']
        c.update(n=1,lost=int(bool(a) and not b),gained=int(bool(b) and not a),
                 both=int(bool(a and b)),neither=int(not a and not b))
        if not (a and b):continue
        for key,u in a.items():
            d=u['area']-b[key]['area']
            c.update({key+'_saved':d,key+'_base':u['area'],key+'_lower':int(d>1.e-6),
                      key+'_higher':int(d < -1.e-6),key+'_same':int(b[key]['solution']==u['solution'])})
    return dict(c)


def report(paths,dst,extra=()):
    versions=(code(),reference(),*extra)
    panel={}
    config=None
    for f in paths:
        common,result=load(f,versions)
        if not panel:config=common
        check(config==common and f.stem not in panel,'different cohorts or repeated arm')
        panel[f.stem]=result
    target=paths[0].stem
    for k,v in panel.items():
        dif=contrast(panel[target]['rows'],v['rows'])
        v['metrics']=dif
        print(k,v['cost']['solved'],*[dif[q] for q in ('both','lost','gained')],
             [(j,dif.get(j+'_lower'),dif.get(j+'_higher'),round(dif.get(j+'_saved',0),4))
                for j in ('first','phase','best')],round(v['cost']['search'],4),round(v['cost']['cpu'],4))
    if dst:dst.write_bytes(gzip.compress(raw(dict(reference=target,runs=panel)),mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run')
    q.add_argument('source',type=Path)
    q.add_argument('out',type=Path)
    q.add_argument('--seed',type=int,default=6703)
    q.add_argument('--take',type=int,default=16)
    q.add_argument('--width',type=int,default=64)
    q.add_argument('--keys',type=int,choices=(0,1),nargs='+',default=[0,1])
    q=sub.add_parser('compare')
    q.add_argument('paths',type=Path,nargs='+')
    q.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.command=='compare':report(a.paths,a.output)
    else:
        check(a.keys in ([0],[1],[0,1],[1,0]),'modes')
        run(a,code(),dict(width=a.width,keys=a.keys),lambda u:wide(u,a.width,a.keys))
