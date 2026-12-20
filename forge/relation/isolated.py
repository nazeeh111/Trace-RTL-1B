"""Individually map every distinct solution before aggregating per parent.

Evaluation only. Reconstruct and check complete local observation tables,
including cases with no proposal. Preserve every parent in the bootstrap.
"""
from measured import (load,build,ROOT,cpu,sha,Path,sqlite3,time,json,argparse,
                      resource,sys,LIB_HASH,os,version,defaultdict)
sys.path.insert(0,str(ROOT/'order'))
from map_cost import stamp,measured
import numpy as np
from collections import Counter

def write(f,body):
    p=f.with_suffix('.writing')
    p.write_text(json.dumps(body,allow_nan=False,sort_keys=True,indent=2)+'\n')
    p.replace(f)

def evaluate(args):
    start=cpu();tick=time.monotonic()
    if sha(Path(os.environ['LIB']).read_bytes())!=LIB_HASH:raise ValueError('technology')
    args.teacher=None
    rows=load(args)
    labels=sorted(next(iter(rows.values())))
    if 'source' in labels:raise ValueError('reserved method name')
    if not args.compare or not set(args.compare)<=set(labels):raise ValueError('comparison arm')
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as db:
        parents={k:db.execute("select source from examples where id=? and fold='mixed'",(k,)).fetchone()[0] for k in rows}
    parents0={}
    with sqlite3.connect(f'file:{args.ledger}?mode=ro',uri=True) as db:
        for g in sorted(set(parents.values())):
            name=db.execute("select seed from graphs where id=?",(g,)).fetchone()
            if name is None:raise ArithmeticError('unknown parent')
            parents0[g]=name[0]
    seeds=sorted(set(parents0.values()))
    lookup={k:i for i,k in enumerate(seeds)}
    config=dict(mapper=stamp(),corpus=version(),library=LIB_HASH,batch=args.batch,
       code=sha(Path(__file__).read_bytes()+Path(__file__).with_name('measured.py').read_bytes()),
       sources=sha(json.dumps(rows,sort_keys=True).encode()),references=args.compare,
       cases=len(rows),parents=len(seeds),seed=416,replicates=args.replicates)
    output=args.out
    output.mkdir(exist_ok=True,parents=True)
    circuits,graphs=build(args,rows)
    if set(rows)!=set(circuits):raise ArithmeticError('incomplete panel')
    print('begin',config,'unique',len(graphs),flush=True)
    metrics={'free':[0.,None,'free']}
    keys=sorted(graphs)
    timers=Counter()
    for j in range(0,len(keys),args.batch):
        f=output/('part-%07d.json'%j)
        group=keys[j:j+args.batch]
        if f.exists():
            r=json.loads(f.read_text())
            if r['config']!=config or r['keys']!=group:raise ValueError('different comparison')
        else:
            t=cpu();w=time.monotonic()
            m=measured([graphs[k] for k in group])
            r=dict(keys=group,config=config,results=m,cpu=cpu()-t,wall=time.monotonic()-w)
            write(f,r)
        timers.update({k:r[k] for k in ('cpu','wall')})
        metrics.update(zip(group,r['results'],strict=True))
        if (j//args.batch)%10==0:print(j,round(timers['cpu'],3),round(timers['wall'],3),flush=True)
    aggregate=np.zeros((len(labels)+1,len(seeds)),dtype=np.float64)
    counts=[Counter() for _ in labels]
    details=[]
    for k,item in sorted(circuits.items()):
        a,s,_=metrics[item['source']]
        seed=parents0[parents[k]]
        i=lookup[seed]
        aggregate[-1,i]+=a
        detail=dict(key=k,seed=seed,metrics={l:metrics[v] for l,v in item.items()})
        details.append(detail)
        for j,l in enumerate(labels):
            b,t,_=metrics[item[l]]
            eligible=s is not None and t is not None and min(s,t)>=0
            saved=a-b if eligible and b<a else 0.
            counts[j].update(dict(raw=a-b,win=int(saved>0),lost=int(b>a),
                different=int(item[l]!=item['source']),untimed=int(not eligible)))
            aggregate[j,i]+=saved
    if not len(seeds) or not aggregate[-1].sum()>0:raise ArithmeticError('empty panel')
    # Resample parent seeds, keeping all associated cut observations together.
    rng=np.random.Generator(np.random.PCG64(config['seed']))
    resample=rng.multinomial(len(seeds),np.full(len(seeds),1./len(seeds)),size=args.replicates)
    totals=resample@aggregate.T
    if not totals[:,-1].min()>0:raise ArithmeticError('zero sampled area')
    samples=totals[:,:-1]/totals[:,[-1]]
    area=float(aggregate[-1].sum())
    scores={}
    def limits(x):
        return [float(v) for v in np.percentile(x,[2.5,97.5])]
    for j,l in enumerate(labels):
        gain=aggregate[j].sum()/area
        contrasts={}
        for c in args.compare:
            i=labels.index(c)
            contrasts[c]=dict(difference=float(gain-aggregate[i].sum()/area),
                  interval=limits(samples[:,j]-samples[:,i]),
                  better=int((aggregate[j]>aggregate[i]+1e-7).sum()),
                  worse=int((aggregate[j]<aggregate[i]-1e-7).sum()))
        scores[l]=dict(gain=float(gain),interval=limits(samples[:,j]),raw=float(counts[j].pop('raw')/area),
                      counts=counts[j],contrasts=contrasts)
        print(l,round(gain,7),counts[j]['win'],flush=True)
    details_hash=sha(json.dumps(details,sort_keys=True).encode())
    write(output/'windows.json',details)
    record=dict(config=config,source_area=area,results=scores,unique=len(keys),mapping=timers,
                times=[cpu()-start,time.monotonic()-tick],peak_kib=max(resource.getrusage(kind).ru_maxrss
                    for kind in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)),details=details_hash,
                units=dict(gain='fraction of total reference area',interval='percentile, parent-seed bootstrap'))
    write(output/'report.json',record)
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','ledger','out'):p.add_argument(k,type=Path)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--compare',nargs='+',required=True)
    p.add_argument('--count',type=int)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--replicates',type=int,default=10000)
    evaluate(p.parse_args())
