"""Score first choices, equal-budget search, exact references and mapped area."""
from map_comparison import measured,validate,stamp,Graph,cpu,digest,time,resource,sha,torch
from map_comparison import start,save,cases,summarize,Path,Counter
from pivot import Policy,proposals,signature,evaluate,np
from change_axes import solve,emit
from coordinates import diagram
from teach_coordinates import read_db,read_blocks,identity,code
from itertools import islice
import json,argparse

def panel(args):
    db=start(args.source)
    ds,src,counts=read_db(args.data)
    if src!=identity(db):raise ValueError('data mismatch')
    count=args.count or counts[args.fold]
    data=list(islice(cases(db,args.fold),count))
    keys=[k for _,_,_,k,*_ in read_blocks(ds,args.fold,count)]
    db.close()
    if len(data)!=count:raise ValueError('case count')
    return ds,data,dict(manifest=digest(repr(data).encode()),targets=digest(''.join(keys).encode()),
        count=count,source=src,labels=code(),split=args.fold)

def policies(args):
    arms={k:k for k in ('first','variation','depend','reuse','density')}
    weights={}
    for s in args.seeds:
        for name in args.modes:
            path=args.models/f'{name}-{s}'/'best.safetensors'
            if not (path.parent/'report.json').exists():raise ValueError('training incomplete')
            label=f'{name}-{s}'
            weights[label]=sha(path)
            arms[label]=Policy(path)
            if s==68 and name=='delta':
                arms['initial']=Policy(path.parent/'initial.safetensors')
                weights['initial']=sha(path.parent/'initial.safetensors')
                arms['hidden']=Policy(path,hide=True)
                arms['int8']=Policy(path,q8=True)
    return arms,weights

def propose(arms,entry,row,stats,graphs,details):
    family,_,tag,n,roots,goal=entry
    kind,ref,width,_,labels,*_=row
    x,c,b=labels
    if width!=n or ref!=tag or kind!=family or c[0]!=goal:raise ValueError('original target')
    # Recompute the online inputs without teacher evaluation before
    # ranking. Only the selected moves get scores from the full table.
    t=cpu();light,_,_=evaluate(n,roots)
    stats['features']+=cpu()-t
    if not np.array_equal(x,light):raise ArithmeticError('teacher features')
    pins=list(range(2,2*n+2,2))
    results={};memo={}
    def store(label,sequence,order,cost,queries):
        row=(tuple(sequence),tuple(order))
        if row not in memo:
            g=Graph(n)
            g.out=emit(g,pins,roots,*row)
            g=validate(g.prune(),roots)
            key=digest(g.binary())
            graphs[key]=g
            memo[row]=key
        results[label]=[memo[row],int(cost)]
        details[label]=[list(map(int,sequence)),list(map(int,order)),int(queries)]
    def one(label,i,charges):
        store(label,() if i==0 else (int(i),),b[i].tolist(),c[i],charges)
    one('ordered',0,1)
    u=1+n*(n-1)
    one('all-linear',int(c[:u].argmin()),u)
    one('all-moves',int(c.argmin()),len(c))
    rand=np.random.default_rng(int(tag[:12],16))
    cand=[0,*rand.choice(len(c)-1,3,replace=False)+1]
    one('random',cand[int(c[cand].argmin())],4)
    for name,policy in arms.items():
        t=cpu()
        cand,first=proposals(light,policy,3)
        stats['ranking-'+name]+=cpu()-t
        chosen=int(cand[c[cand].argmin()])
        one(name,chosen,len(cand))
        if name in ('first','variation','depend','reuse','density','delta-68','delta-413','delta-862','int8'):
            one(name+'-initial-choice',first,1)
            t=cpu()
            plan,value,queries=solve(n,roots,policy,rounds=3,limit=3)
            stats['chain-'+name]+=cpu()-t
            if value>int(c[chosen]) or (plan[0][0] if plan[0] else 0)!=chosen:
                raise ArithmeticError('online trajectory')
            store(name+'-chain',*plan,value,queries)
    return [family,tag,results]

def run(args):
    torch.set_num_threads(1)
    ds,data,cfg=panel(args)
    arms,weights=policies(args)
    args.out.mkdir(exist_ok=True,parents=True)
    cfg.update(code=sha(Path(__file__)),model=signature(),solver=sha(Path(__file__).with_name('change_axes.py')),
            weights=weights,arms=list(arms),batch=args.batch,mapper=stamp())
    print('begin',cfg,flush=True)
    labels=read_blocks(ds,args.fold,len(data))
    allrows=[];timers=Counter();spent={}
    for off in range(0,len(data),args.batch):
        samples=data[off:off+args.batch]
        batch=list(islice(labels,len(samples)))
        dst=args.out/f'part-{off:05d}.json'
        if dst.exists():
            part=json.loads(dst.read_text())
            if part['config']!=cfg:raise ValueError('changed protocol')
        else:
            tic=cpu();wall=time.monotonic();stats=Counter()
            rows=[];graphs={};traces={}
            for entry,row in zip(samples,batch,strict=True):
                details={}
                rows.append(propose(arms,entry,row,stats,graphs,details))
                traces[entry[2]]=details
            t=cpu()
            keys=sorted(graphs)
            by={}
            for j in range(0,len(keys),24):
                ids=keys[j:j+24]
                by.update(zip(ids,measured([graphs[k] for k in ids]),strict=True))
            stats.update(mapping=cpu()-t,cpu=cpu()-tic,wall=time.monotonic()-wall,unique=len(keys))
            for family,tag,items in rows:
                for name,(k,p) in items.items():
                    a,s,net=by[k]
                    items[name]=[a,s,p,k,net]
            part=dict(config=cfg,rows=rows,trace=traces,times=stats)
            save(dst,part)
        timers.update(part['times']);allrows.extend(part['rows'])
        for row in part['trace'].values():
            for name,(seq,_,calls) in row.items():
                spent.setdefault(name,Counter()).update(exact_calls=calls,actions=len(seq))
        if off%(4*args.batch)==0:print('measured',len(allrows),timers['unique'],round(timers['cpu'],2),flush=True)
    totals=summarize(allrows,'ordered')
    def trim(table):
        for key,result in table.items():
            result.pop('comparisons')
        return table
    families={k:trim(summarize([v for v in allrows if v[0]==k],'ordered')) for k in sorted({v[0] for v in allrows})}
    result=dict(config=cfg,summary=totals,families=families,effort=spent,time=timers,gpu_seconds=0,
                rss_kib=max(resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
    save(args.out/'report.json',result)
    for name,r in totals.items():
        print(name,r['logic_cost'],r['smaller'],r['larger'],round(r['gain'],6),round(r['raw_gain'],6),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','data','models','out'):p.add_argument(name,type=Path)
    p.add_argument('--modes',nargs='+',default=['delta','single','linear','blind','shuffle'])
    p.add_argument('--seeds',nargs='+',type=int,default=[68,413,862])
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--fold',choices=['dev','unseen'],default='unseen')
    p.add_argument('--batch',type=int,default=16)
    run(p.parse_args())
