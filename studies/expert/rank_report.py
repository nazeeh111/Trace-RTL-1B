"""One- and three-submission evaluation on implemented windows.

The common candidate pool is fixed before any learner scores it. All
members of a family stay together for resampling. A window represents
a small local diagnostic and cannot establish whole-design savings.
"""
from cones import windows,unit,Path,Counter,sha,time,check,np,json
from teach_area import restore,evaluate,file_sha,code as model_revision,torch
import argparse
import gzip
import resource


def raw(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def build(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tasks,_,meta=windows(a.build,'dev',a.dev)
    records=[]
    for q in tasks:
        cells,size,level=zip(*(v[2] for v in q.versions))
        cost,length=zip(*q.price)
        scores=dict(ordered=[0]*len(cost),aig=list(size),length=list(length),
                    price=list(cost),flow=list(cells))
        records.append(dict(tag=q.tag,parent=q.parent,programs=q.programs,metrics=q.metrics,
                            scores=scores))
    neural={}
    for spec in a.models:
        name,file=spec.split('=',1)
        check(name.isalnum() and name not in records[0]['scores'],'duplicate method')
        path=Path(file)
        net,info=restore(path)
        cfg=info['meta']['spec']
        check(cfg['version']==model_revision(),'model changed')
        if cfg['recipe']['domain']=='cones':check(cfg['data']['validation']==meta,'different development set')
        counts,rows,cpu=evaluate(net,tasks,True)
        for q,(tag,group,hashes,values,z) in zip(records,rows,strict=True):
            check((tag,group,hashes,values)==(q['tag'],q['parent'],q['programs'],q['metrics']),'misaligned labels')
            q['scores'][name]=z
        neural[name]=dict(cpu=cpu,counts=counts,model=file_sha(path))
    return dict(source=meta,neural=neural,records=records)


def measure(data,baseline='flow',seed=619):
    records=data['records']
    groups=sorted(set(q['parent'] for q in records))
    keys=sorted(records[0]['scores'])
    cnt=data['source']['counts']
    check(len(groups)==data['source']['parents']>1 and baseline in keys and
          len(records)==len({q['tag'] for q in records})==cnt['tasks'],'coverage')
    parents={p:i for i,p in enumerate(groups)}
    totals={k:Counter() for k in keys}
    values=np.zeros((len(groups),len(keys),4))
    denom=np.zeros(len(groups))
    inspected=Counter()
    for q in records:
        p=parents[q['parent']]
        charges=np.asarray([unit(a) for a,s,h in q['metrics']])
        n=len(charges)
        check(len(q['programs'])==len(set(q['programs']))==n and n>0 and
              sorted(q['scores'])==keys and all(s>=0 and len(h)==64 for a,s,h in q['metrics']),'row')
        start=charges[0]
        denom[p]+=start
        inspected.update(tasks=1,choices=n-1,original=int(start),oracle=int(start-min(charges)),
                         useful=int(min(charges)<start),varying=int(max(charges)!=min(charges)))
        for j,k in enumerate(keys):
            z=np.array(q['scores'][k],dtype=float)
            check(z.shape==(n,) and np.isfinite(z).all(),'scores')
            order=np.argsort(z[1:],kind='stable')+1
            chosen=order[0] if n>1 else 0
            delta=int(start-charges[chosen])
            best=int(start-min(charges[np.r_[0,order[:3]]]))
            i,h=np.triu_indices(n,k=1)
            diff=charges[i]-charges[h]
            rank=z[i]-z[h]
            totals[k].update(right=int((diff*rank>0).sum()),equal=int(((rank==0)&(diff!=0)).sum()),
                       variable=int((diff!=0).sum()),win=int(delta>0),worse=int(delta<0),raw=delta,
                       saved=max(delta,0),best=best,won=int(best>0),attempts=min(3,n-1))
            values[p,j]+=np.array([delta,max(delta,0),best,int(delta>0)])
    check(inspected['useful']==cnt['useful'] and inspected['varying']==cnt['varying'] and
          inspected['choices']+inspected['tasks']==cnt['graphs'],'changed labels')
    for k in data['neural']:
        for var in ('right','equal','variable','win','worse','raw','saved'):
            check(totals[k][var]==data['neural'][k]['counts'][var],'replay discrepancy')
    rng=np.random.default_rng(seed)
    m=len(groups)
    samples=rng.multinomial(m,[1./m]*m,size=20000)
    den=(samples@denom)[:,None]
    i=keys.index(baseline)
    reports={}
    for j,k in enumerate(keys):
        r=totals[k]
        accuracy=(r['right']+.5*r['equal'])/max(1,r['variable'])
        gains=values[:,j,:3].sum(0)/denom.sum()
        contrast=values[:,j,:3]-values[:,i,:3]
        boot=(samples@contrast)/den
        reports[k]=dict(counts=dict(r),rate=gains.tolist(),accuracy=accuracy,
                  difference=(contrast.sum(0)/denom.sum()).tolist(),
                  interval=np.quantile(boot,[.025,.975],axis=0).tolist())
    return dict(ledger=dict(inspected),methods=reports,groups=m,reference=baseline,seed=seed,replicates=len(samples),
                measures=['raw','retained','three'])


def run(a):
    start=time.process_time()
    wall=time.monotonic()
    if a.build:
        data=build(a)
        a.file.write_bytes(gzip.compress(raw(dict(data=data,digest=sha(raw(data)))),mtime=0))
    saved=json.loads(gzip.decompress(a.file.read_bytes()))
    check(saved['digest']==sha(raw(saved['data'])),'receipt checksum')
    summary=measure(saved['data'],baseline=a.reference)
    summary.update(cpu=time.process_time()-start,wall=time.monotonic()-wall,gpu_seconds=0,
                 peak_kib=resource.getrusage(0).ru_maxrss,digest=saved['digest'])
    print('measured',summary['ledger'],summary['groups'])
    for k,r in summary['methods'].items():
        print(k,round(r['accuracy'],4),r['counts']['win'],r['counts']['worse'],
              *[round(z*100,4) for z in r['rate']],
              [round(z[1]*100,4) for z in r['interval']])
    if a.out:a.out.write_bytes(raw(summary)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('models',nargs='*')
    p.add_argument('--build',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--dev',type=int,default=120)
    p.add_argument('--reference',default='flow')
    run(p.parse_args())
