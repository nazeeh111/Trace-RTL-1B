"""Matched feedback and full-table transfer for frozen synthesis policies.

A request may refine after receiving a counterexample. No weights change.
The final program must satisfy the complete joint table. Only masks in
the current query are given to a policy during the partial-table trial.
"""
from pathlib import Path
from collections import Counter,defaultdict
import time,json,resource,random,argparse,hashlib
from trial import select,check
from search import solve,torch,configure,restricted
from operand import Policy,fingerprint
from package import sha
from rollout import write,digest
from refute import initial,reveal,refute,sample

def policy(path,mode):
    if mode=='fixed':return configure(path)
    if mode not in ('float','int8','mask'):raise ValueError('policy')
    net=Policy(path,q8=mode=='int8',ablate=mode=='mask')
    return 'contract',1,net

def discover(data,net,args,kind,width):
    t=time.process_time();tick=time.monotonic()
    known=[initial(p,k,args.fraction) for k,_,_,p,_ in data]
    pending=list(range(len(data)))
    costs=[0]*len(data)
    accepted={}
    stats=Counter(n=len(data));rounds=[]
    for r in range(args.rounds):
        if not pending:break
        requests=[(reveal(data[i][3],known[i]),min(args.limit,len(data[i][4].gates))) for i in pending]
        plans,expanded=solve(requests,net,beam=width,limit=args.limit)
        again=[]
        start=len(accepted)
        failures=checks=more=0
        for i,solutions,(problem,_),states in zip(pending,plans,requests,expanded,strict=True):
            key,seed,group,p,a=data[i]
            costs[i]+=states
            bad=0
            for q in solutions:
                wrong=refute(p,q.verify(problem))
                checks+=1
                if wrong&known[i]:raise ArithmeticError('proposal fails observed rows')
                if not wrong:
                    accepted[i]=q.verify(p)
                    break
                failures+=1
                bad|=wrong
            if i in accepted or not bad or r+1==args.rounds:continue
            # Keep the same upper bound on new rows. Count each proof
            # query, including unsuccessful candidate programs.
            count=min(args.witnesses,bad.bit_count())
            if kind=='random':bits=p.mask^known[i]
            elif kind=='counterexample':bits=bad
            else:raise ValueError('feedback')
            evidence=sample(bits,count,int(key,16)+r*1009+9283)
            if evidence&known[i] or evidence.bit_count()!=count:raise ArithmeticError('invalid feedback')
            known[i]|=evidence;more+=count
            again.append(i)
        step=dict(tasks=len(pending),checks=checks,refuted=failures,supplied=more,
                  proved=len(accepted)-start,expanded=sum(expanded))
        stats.update(step)
        rounds.append(step)
        pending=again
    records=[]
    for i,(key,seed,kind0,p,a) in enumerate(data):
        before=a.charge()
        q=accepted.get(i)
        after=q.charge() if q else before
        stats.update(cost=before,retained=min(before,after),coupled=int(not p.cartesian()))
        if q:
            stats.update(cheaper=int(after<before),equal=int(after==before),worse=int(after>before),
                         mutual=int(not restricted(p,a.run(p),'individual').valid(*q.run(p))))
        records.append([key,seed,before,after,costs[i],[q.gates,q.roots] if q else None])
    summary=dict(stats,rounds=rounds,beam=width,feedback=kind,solved=len(accepted),
                 first=rounds[0]['proved'],nominal=round(1-stats['retained']/stats['cost'],8),
                 cpu=round(time.process_time()-t,5),wall=round(time.monotonic()-tick,5))
    return summary,records

def run(args):
    torch.set_num_threads(1)
    if not 1<=args.rounds<=6 or not 1<=args.witnesses<=32:raise ValueError('budget')
    if not args.name.replace('-','').isalnum():raise ValueError('name')
    data=select(args.source,args.start,args.stop,'mixed',args.count)
    manifest=hashlib.sha256(''.join(k for k,*_ in data).encode()).hexdigest()
    recipe=dict(start=args.start,stop=args.stop,count=args.count,fraction=args.fraction,
                witnesses=args.witnesses,rounds=args.rounds,limit=args.limit)
    code=digest([fingerprint()]+[sha(Path(__file__).with_name(k+'.py')) for k in
               ['panel','trial','shrink','search','refute']])
    meta=dict(split='mixed',manifest=manifest,designs=len({e[1] for e in data}),
              sources=Counter(z[2] for z in data),settings=recipe,implementation=code)
    args.out.mkdir(exist_ok=True,parents=True)
    report=args.out/'report.json'
    if report.exists():
        document=json.loads(report.read_text())
        if not all(document.get(k)==v for k,v in meta.items()):raise ValueError('changed panel')
    else:document=dict(meta,arms={})
    model=policy(args.policy,args.mode)
    key=args.policy.split('+',1)[-1].split(':')[-1]
    model_sha=sha(Path(key)) if Path(key).is_file() else args.policy
    for tag in args.conditions:
        name=args.name+'-'+tag
        if name in document['arms']:
            saved=document['arms'][name]
            if (saved['model']!=model_sha or saved['beam']!=args.beam or saved['mode']!=args.mode
                    or sha(args.out/(name+'.json'))!=saved['receipt']):
                raise ValueError('changed model or output')
            continue
        if tag=='full':
            summary,records=check(data,'c1+'+key,name,args.beam,'joint',0,args.limit,model)
        else:summary,records=discover(data,model,args,tag,args.beam)
        dest=args.out/(name+'.json')
        write(dest,records)
        summary.update(model=model_sha,mode=args.mode,receipt=sha(dest),
                       rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(name,'solved',summary['solved'],'cheaper',summary.get('cheaper',0),
              'nominal',summary['nominal'],'cpu',summary['cpu'],'wall',summary['wall'],flush=True)
        document['arms'][name]=summary
        write(report,document)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('name');p.add_argument('policy')
    p.add_argument('--mode',choices=['fixed','float','int8','mask'],default='float')
    p.add_argument('--conditions',nargs='+',choices=['full','counterexample','random'],
                   default=['full','counterexample','random'])
    for k,v in dict(start=400,stop=590,count=1024,rounds=3,witnesses=6,beam=4,limit=7).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--fraction',type=float,default=.35)
    run(p.parse_args())
