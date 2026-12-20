"""First sequence versus matched search. All graphs remain in the denominator."""
from train_rect import (Path,torch,np,Counter,read,decode,check_graph,realize,original,sha,dump,
                        resource,time,json,argparse,signature)
from rect_policy import Policy
from rect_data import read as data
from rect_teacher import stamp,measured,cpu
from rectangles import Graph,decoder

def fallback(task):
    bank=Graph(task.c+task.lanes*task.p)
    full=task.residual(0)
    for i in range(task.lanes):
        pins=[2*(1+task.c+i*task.p+j) for j in range(task.p)]
        pins+=[2*(j+1) for j in range(task.c)]
        out=decoder(bank,pins,len(pins),[full],())
        bank.out.append(out[full])
    return bank.prune()

def write(path,record):
    tmp=path.with_suffix('.writing')
    tmp.write_bytes(dump(record)+b'\n')
    tmp.replace(path)

def predictors(args):
    policies=dict(greedy='greedy')
    hashes={}
    for seed in args.seeds:
        for method in args.methods:
            label=method+'-'+str(seed)
            f=args.models/label/'final.safetensors'
            if not (f.parent/'report.json').is_file():raise ValueError('training incomplete '+label)
            policies[label]=Policy(f).model
            hashes[label]=sha(f.read_bytes())
            if seed==139 and method=='physical':
                policies['int8']=Policy(f,int8=True).model
                cold=f.with_name('initial.safetensors')
                policies['cold']=Policy(cold).model
                hashes['cold']=sha(cold.read_bytes())
    return hashes,policies

def block(cases,policies):
    t=cpu();tic=time.monotonic()
    lookup={};graphs={};budgets={}
    tasks=[]
    def insert(task,g):
        check_graph(task,g)
        key=sha(g.binary())
        graphs.setdefault(key,g)
        return key
    for name,seed,task in cases:
        q=original(task)
        source=insert(task,realize(task,q) if q is not None else fallback(task))
        lookup[name]=dict(key=name,source=source,seed=seed,covered=q is not None)
        tasks.append(task)
    for key,policy in policies.items():
        for width in (1,4):
            begin=cpu()
            answers,stats=decode(tasks,policy,width)
            label=key+('-first' if width==1 else '-search')
            for (name,seed,task),plans in zip(cases,answers,strict=True):
                found=[]
                for q in plans:
                    graph=insert(task,realize(task,q))
                    if graph not in found:found.append(graph)
                    if len(found)==(1 if width==1 else 3):break
                lookup[name][label]=found
            budgets[label]=dict(cpu=cpu()-begin,**stats)
    start=cpu()
    keys=sorted(graphs)
    mapped={}
    for j in range(0,len(keys),48):
        group=keys[j:j+48]
        m=measured([graphs[h] for h in group])
        mapped.update(zip(group,m,strict=True))
    return dict(rows=lookup,metrics=mapped,arms=budgets,mapping_cpu=cpu()-start,cpu=cpu()-t,wall=time.monotonic()-tic)

def report(records):
    gains=[];total=Counter();stats={};activity={};areas=[]
    labels=sorted(records[0]['arms'])
    for r in records:
        total.update(distinct=len(r['metrics']),mapping_cpu=r['mapping_cpu'],cpu=r['cpu'],wall=r['wall'])
        for name,counts in r['arms'].items():activity.setdefault(name,Counter()).update(counts)
        for _,b in sorted(r['rows'].items()):
            area,slack,_=r['metrics'][b['source']]
            total.update(tasks=1,source=area,valid=slack>=0,cover=b['covered'])
            areas.append(area);line=[]
            for k in labels:
                raw=[r['metrics'][i] for i in b[k]]
                live=[m for m in raw if min(slack,m[1])>=0]
                best=min(live,key=lambda m:m[0]) if live else (area,slack,'')
                summary=stats.setdefault(k,Counter())
                summary.update(trials=len(raw),untimed=sum(m[1]<0 for m in raw),
                        absent=int(not raw),wins=best[0]<area,larger=best[0]>area,
                        raw_savings=area-best[0],saved=max(0.,area-best[0]))
                line.append(max(0.,area-best[0]))
            gains.append(line)
    rng=np.random.default_rng(10285)
    a=np.asarray(areas)
    diff=np.asarray(gains)
    boot=rng.multinomial(len(a),np.full(len(a),1./len(a)),size=3000)
    distribution=(boot@diff)/(boot@a)[:,None]
    for i,k in enumerate(labels):
        s=stats[k]
        compare={}
        for m in ['greedy','imitation-139','structure-139','physical-139']:
            other=m+('-first' if k.endswith('first') else '-search')
            if other not in labels:continue
            j=labels.index(other)
            compare[other]=dict(delta=float((diff[:,i]-diff[:,j]).sum()/a.sum()),
                               interval=np.percentile(distribution[:,i]-distribution[:,j],[2.5,97.5]).tolist())
        s.update(gain=s['saved']/total['source'],mean=float(np.mean(diff[:,i]/a)))
        stats[k]=dict(s,contrasts=compare)
    return dict(total=total,results=stats,work=activity)

def run(a):
    torch.set_num_threads(1)
    key,groups=data(a.data)
    hashes,policies=predictors(a)
    a.out.mkdir(exist_ok=True,parents=True)
    identity=dict(data=key,weights=hashes,script=sha(Path(__file__).read_bytes()),features=signature(),
                  mapper=stamp(),step=a.step,fold=a.fold,limit=a.limit)
    cases=groups[a.fold][:a.limit or None];records=[]
    for lo in range(0,len(cases),a.step):
        path=a.out/f'part-{lo:05d}.json'
        batch=cases[lo:lo+a.step]
        if path.is_file():
            rec=json.loads(path.read_text())
            if rec['identity']!=identity or set(rec['rows'])!={q[0] for q in batch}:raise ValueError('stale block')
        else:
            rec=block(batch,policies)
            rec.update(identity=identity)
            write(path,rec)
        records.append(rec)
        print(lo,len(rec['metrics']),round(rec['cpu'],2),round(rec['wall'],2),
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    results=report(records)
    write(a.out/'report.json',dict(identity=identity,**results,
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(results['total'])
    for name,d in results['results'].items():
        print(name,d['wins'],d['larger'],d['absent'],round(d['gain'],6),round(d['raw_savings'],3))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','models','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['dev','wide','payload'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[139,431,907])
    p.add_argument('--methods',nargs='+',default=['physical','imitation','structure','shuffle','local','delay'])
    p.add_argument('--step',type=int,default=8)
    p.add_argument('--limit',type=int,default=0)
    run(p.parse_args())

