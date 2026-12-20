"""Generate counterfactual training programs with audited, local implementation costs.

A teacher can describe a different circuit from the one found by the
deployed search. Collect feasible solutions reached by the *current*
policy, including those with a higher nominal cost. Keep the incumbent
and re-evaluate all candidates behind the original observation cones.
The mixed families are never used in this program.
"""
from pathlib import Path
from collections import Counter
import json,time,resource,hashlib,argparse
from trial import select
from operand import Policy,fingerprint
from search import solve,torch
from measured import build,measure,cpu,sha,LIB_HASH,FLOW,STA,version
from specification import Solution

def write(path,row):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)

def digest(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())

def search(args,data,model,meta):
    rows={};summary=Counter();cpu_time=wall=0.
    for offset in range(0,len(data),args.group):
        path=args.out/('plans-%05d.json'%offset)
        tasks=data[offset:offset+args.group]
        if path.is_file():
            batch=json.loads(path.read_text())
            if batch['meta']!=meta:raise ValueError('changed rollout metadata')
        else:
            t=cpu();w=time.monotonic()
            req=[(p,min(args.limit,len(a.gates)+1)) for _,_,_,p,a in tasks]
            results,counts=solve(req,('contract',args.contraction,model),
                                 beam=args.beam,limit=args.limit,extra=1)
            output={}
            for (tag,seed,kind,p,a),plans,n in zip(tasks,results,counts,strict=True):
                options=[x.verify(p) for x in plans if x!=a]
                # The solver sorts by nominal charge and then likelihood.
                # Retain a range of programs instead of truncating to the
                # shortest when many legal solutions share a boundary.
                if len(options)>args.keep:
                    indices=[round(i*(len(options)-1)/(args.keep-1)) for i in range(args.keep)]
                    options=[options[i] for i in indices]
                output[tag]=dict(seed=seed,kind=kind,expanded=n,
                                 plans=[[q.gates,q.roots] for q in options])
            batch=dict(meta=meta,output=output,cpu=round(cpu()-t,5),wall=round(time.monotonic()-w,5))
            write(path,batch)
        if list(batch['output'])!=[row[0] for row in tasks]:raise ValueError('different tasks')
        cpu_time+=batch['cpu'];wall+=batch['wall']
        for key,entry in batch['output'].items():
            n=len(entry['plans'])
            summary.update(tasks=1,expanded=entry['expanded'],different=int(n>0),alternatives=n,
                           multiple=int(n>=2))
            if n:rows[key]={'p'+str(i):v for i,v in enumerate(entry['plans'])}
        print('rollout',dict(summary),round(cpu_time,3),round(wall,3),flush=True)
    return rows,dict(summary,cpu=round(cpu_time,5),wall=round(wall,5))

def score(args,rows,meta):
    t=cpu();w=time.monotonic()
    cases,pools=build(args,rows)
    if set(cases)!=set(rows):raise ArithmeticError('incomplete graph recovery')
    prepare=[round(cpu()-t,5),round(time.monotonic()-w,5)]
    cost={'free':(0.,None)}
    times=[];all_keys=sorted(pools)
    key=digest([meta,rows])
    print('graphs',len(cases),len(pools),'prepare',prepare,flush=True)
    for i in range(0,len(pools),args.batch):
        keys=all_keys[i:i+args.batch]
        path=args.out/('map-%06d.json'%i)
        if path.exists():
            batch=json.loads(path.read_text())
            if batch['id']!=key or keys!=batch['graphs']:raise ValueError('mapping data changed')
        else:
            t=cpu();w=time.monotonic()
            pairs,net=measure([pools[x] for x in keys])
            batch=dict(id=key,net=net,graphs=keys,pairs=pairs,
                       cpu=round(cpu()-t,5),wall=round(time.monotonic()-w,5))
            write(path,batch)
        cost.update(zip(keys,batch['pairs'],strict=True))
        times.append([batch['cpu'],batch['wall']])
        if i%(10*args.batch)==0:print('graphs mapped',min(i+args.batch,len(pools)),flush=True)
    entries={};stats=Counter()
    for tag in sorted(cases):
        metrics={k:cost[x] for k,x in cases[tag].items()}
        measured=metrics['source']
        if measured[1] is None or measured[1]<0 or measured[0]<=0:
            stats['unusable_source']+=1
            continue
        items=[(body,metrics[k]) for k,body in rows[tag].items()
               if metrics[k][1] is not None and metrics[k][1]>=0 and metrics[k][0]>0]
        if not items:
            stats['unusable_candidates']+=1
            continue
        area=measured[0]
        sizes=[q[1][0] for q in items]
        stats.update(usable=1,improvable=int(min(sizes)<area),worse=int(max(sizes)>area),
                     decisive=int(min(sizes+[area])<max(sizes+[area])),
                     competing=int(min(sizes)<max(sizes)))
        entries[tag]=dict(source=measured,items=items)
    return entries,dict(stats,unique_maps=len(pools),prepare=prepare,steps=len(times),
                        cpu=round(sum(q[0] for q in times),5),wall=round(sum(q[1] for q in times),5))

def run(args):
    torch.set_num_threads(1)
    if min(args.count,args.batch,args.group)<1 or not 2<=args.keep<=8:raise ValueError('budget')
    t=cpu();w=time.monotonic()
    data=select(args.source,args.start,args.stop,'fit',args.count)
    if any(z[2] in ('mix','blend') for z in data):raise ValueError('invalid family')
    cfg={k:getattr(args,k) for k in ('start','stop','count','batch','group','limit','beam','keep','contraction')}
    code=sha(b''.join(Path(__file__).with_name(x+'.py').read_bytes() for x in
                       ('rollout','measured','shrink','search','trial')))
    model=Policy(args.policy,args.decoder)
    meta=dict(settings=cfg,initial=sha(Path(args.policy).read_bytes()),program=code,
              features=fingerprint(),corpus=version(),library=LIB_HASH,flow=sha((FLOW+STA).encode()),
              fit=digest([z[0] for z in data]),families=Counter(z[2] for z in data))
    print('training only',meta,flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    rows,search_stats=search(args,data,model,meta)
    entries,impl=score(args,rows,meta)
    write(args.out/'training.json',entries)
    report=dict(meta=meta,search=search_stats,implementation=impl,labels=digest(entries),
                current_cpu=round(cpu()-t,4),current_wall=round(time.monotonic()-w,4),
                peak_kib=max(resource.getrusage(t).ru_maxrss for t in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]))
    write(args.out/'report.json',report)
    print('complete',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['source','ledger','policy','out']:p.add_argument(key,type=Path)
    p.add_argument('--decoder',type=Path)
    for key,x in dict(start=0,stop=560,count=8192,batch=96,group=256,limit=7,beam=6,
                      keep=4,contraction=1).items():p.add_argument('--'+key,type=int,default=x)
    run(p.parse_args())
