"""On-policy decoder comparisons over untouched-by-adapter archived relations.

Each treatment gets the identical questions, beam width, depth and
termination rules. The costs of all verified emitted circuits are recorded
by an external mapper *after* search. Report coverage separately, the
unconditional paired failure table, and area only on common solutions.
This is a decoder diagnostic. The parent model used this internal split
for development. This split is never a substitute for processor transfer.
"""
from premium import (Path,sys,torch,sha,raw,check,json,np,Counter,defaultdict,sqlite3,
         resource,argparse,os,time,model,freeze,read,cpu,code as adapter,Writer,restore,TASKS)
from proposals import (checked_source,sample,create,commit,tools,one,value,task,BASE)
from policybeam import load as rule
from types import SimpleNamespace


def code():return sha(Path(__file__).read_bytes()+adapter().encode())


def build(a):
    if a.arm in ('contract','ordered'):
        m,info=rule(a.arm)
        return m,dict(rule=a.arm,stamp=info)
    actor=model(a.parts,a.mode)
    meta=dict(model=actor.model.metadata)
    if a.arm=='frozen':return actor,meta
    check(a.weights is not None and a.arm.isalnum(),'model required')
    f=a.weights/(a.arm+'.int8.safetensors')
    head,schema=restore(f)
    check(schema['quant']=='int8' and schema['step']>0,'missing quantization')
    path=a.weights/'job.json'
    cfg=json.loads(path.read_bytes())
    check(a.start>=cfg['config']['end'] and sha(raw(cfg))==schema['job'],'archive overlap')
    meta.update(head=schema,params=sha(f.read_bytes()))
    return Writer(actor,head,a.direction,not a.single),meta


def outcome(r,item):
    rows=item['kept']
    if not rows:return {}
    check(item['offers']==len(rows),'unpriced candidate')
    fees=[row['charge'] for row in rows]
    cost=[value(r,row,1) for row in rows]
    check(all(b>=0 for a,b in cost),'late local candidate')
    which={'first':0,'phase':int(np.argmin(fees)),'best':int(np.argmin([z[0] for z in cost]))}
    return {k:dict(index=i,solution=sha(raw(rows[i]['solution'])),area=cost[i][0],slack=cost[i][1],
          fee=fees[i],gates=len(rows[i]['solution'][0])) for k,i in which.items()}


def update(q,r):
    q.update(batches=1,cpu=r['cpu'],search=r['search_s'],mapping=r['map_s'],queries=len(r['rows']),
             mapped=len(r['metrics']),expanded=r['stats'].get('expanded',0))
    for item in r['rows']:
        choices=outcome(r,item)
        q.update(solved=int(bool(choices)),answers=len(item['kept']))
        if choices:q.update({k:y['area'] for k,y in choices.items()})


def run(a):
    freeze()
    t=cpu()
    d,cfg=checked_source(a.source)
    policy,metadata=build(a)
    scope=range(a.start,a.stop,8)
    check(1024<=a.start<a.stop<=1216 and a.start%8==0 and a.stop%8==0 and
          1<=a.take<=100 and 1<=a.beam<=10 and a.limit==10 and
          a.direction in (-1.,0.,.5,1.) and a.extra in (0,1),'invalid range')
    settings={k:v for k,v in vars(a).items() if v is not None and not isinstance(v,Path)}
    settings.update(widths=[1,4],top=256,distinct=0)
    stamp=dict(code=code(),metadata=metadata,settings=settings,tools=tools(),source=cfg)
    dst=create(a.out,stamp)
    counts=Counter()
    print('run',sha(raw(stamp)),a.arm,round(cpu()-t,3),flush=True)
    options=SimpleNamespace(**settings)
    for i in scope:
        items=sample(d,i,a.take,a.seed)
        r=read(dst,i)
        if r is None:
            # Make conventional randomized tiebreaks independent of
            # whether a previous group is served from the ledger.
            if hasattr(policy,'rng'):policy.rng=np.random.default_rng(a.seed+i)
            r=one(i,policy,items,options)
            commit(dst,i,r)
        check(r['i']==i and raw(items)==raw([j['profile'] for j in r['rows']]),'wrong batch')
        update(counts,r)
        print(i,{k:round(v,5) for k,v in counts.items()},round(cpu()-t,4),
             resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',sha(raw(stamp)),dict(counts),flush=True)


def report(paths,prefix):
    allrows={}
    infos={}
    config=None
    for p in paths:
        con=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True)
        spec=json.loads(con.execute('select stamp from settings where i=0').fetchone()[0])
        opt=spec['settings']
        common={**spec,'metadata':None,'settings':{k:v for k,v in opt.items() if k not in
                             ('mode','arm','direction','single')}}
        if config is None:config=common
        check(config==common and spec['code']==code(),'different conditions')
        data={}
        cost=Counter()
        for i in range(opt['start'],opt['stop'],8):
            r=read(con,i)
            check(r and i==r['i'],'missing search group')
            update(cost,r)
            for j,item in enumerate(r['rows']):
                h=sha(raw(item['profile'][:2]))
                check(h not in data,'duplicate question')
                data[h]=dict(group=i,index=j,actions=outcome(r,item))
        con.close()
        check(p.stem not in allrows,'duplicate treatment')
        allrows[p.stem]=data
        infos[p.stem]=dict(spec=spec,cost=cost)
    first=paths[0].stem
    ref=allrows[first]
    results={}
    for name,data in allrows.items():
        check(list(data)==list(ref),'different questions')
        out=Counter()
        for key,row in data.items():
            old=ref[key]['actions']
            new=row['actions']
            out.update(n=1,lost=int(bool(old) and not new),gained=int(bool(new) and not old),
                       both=int(bool(new and old)),neither=int(not old and not new))
            if not (old and new):continue
            for k,u in old.items():
                v=new[k]
                diff=u['area']-v['area']
                out.update({k+'_same':int(u['solution']==v['solution']),k+'_lower':int(diff>1.e-6),
                    k+'_higher':int(diff< -1.e-6),k+'_area':v['area'],k+'_reference':u['area'],
                    k+'_saved':diff,k+'_slack_delta':v['slack']-u['slack']})
        results[name]=dict(metrics=dict(out),digest=sha(raw(data)),**infos[name])
        print(name,*[out[k] for k in ('n','lost','gained','neither','both')],
                 [[k,out[k+'_lower'],out[k+'_higher'],round(out[k+'_saved'],4)] for k in
                  ('first','phase','best')],round(infos[name]['cost']['cpu'],4),flush=True)
    dst=dict(reference=first,results=results,rows=allrows)
    if prefix:
        import gzip
        prefix.write_bytes(gzip.compress(raw(dst),mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run')
    for k in ('source','parts','out'):q.add_argument(k,type=Path)
    q.add_argument('--weights',type=Path)
    q.add_argument('--arm',default='frozen')
    q.add_argument('--mode',default='current',choices=['current','permuted','off'])
    q.add_argument('--single',action='store_true')
    for k,v in dict(start=1024,stop=1216,take=16,seed=6703,beam=3,extra=0,limit=10,
                    direction=1.,batch=48).items():q.add_argument('--'+k,type=type(v),default=v)
    q=sub.add_parser('compare')
    q.add_argument('paths',type=Path,nargs='+')
    q.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.command=='run':run(a)
    else:report(a.paths,a.output)
