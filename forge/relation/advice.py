"""Neural guidance for bounded SAT synthesis without excluding any circuit.

On each local relation try to delete at least one gate. A single learned
trajectory suggests phases and counterexample rows. No observed program
is accepted without evaluating all input rows of the joint relation.
"""
from exact import bounded,refutations
from specification import Solution,step,signed,options,residual,close
from shrink import oracle
from operand import Policy,fingerprint
from trial import select
from package import sha
from rollout import digest,write
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import time,json,resource,hashlib,argparse,torch

def closest(x,p):
    best=None
    for i,a in options(x,p.mask):
        low,high=residual(p.allowed,a)
        for j,b in options(x,p.mask):
            errors=(p.mask^((low&~b)|(high&b))).bit_count()
            candidate=(errors,i,j)
            if best is None or candidate<best:best=candidate
            if errors==0:return (i,j)
    return best[1:]

def hints(requests,model,seed=391):
    """One unbranched greedy trajectory. Even an invalid hint is usable."""
    rng=np.random.default_rng(seed)
    live=[p.inputs for p,k in requests]
    instructions=[[] for p,k in requests]
    active=list(range(len(requests)))
    for t in range(max((k for p,k in requests),default=0)):
        groups=defaultdict(list)
        for i in active:
            p,k=requests[i]
            if len(instructions[i])>=k or close(live[i],p) is not None:continue
            groups[len(live[i])].append(i)
        active=[]
        for n,ids in groups.items():
            for offset in range(0,len(ids),64):
                section=ids[offset:offset+64]
                batch=[(live[i],requests[i][0]) for i in section]
                z,_=oracle(batch,model,rng,.55)
                for idx,(x,p),row in zip(section,batch,z,strict=True):
                    known={0,*(signed(s,p.mask) for s in x)}
                    for action in np.argsort(-row,kind='stable'):
                        if row[action]<-1000:break
                        pair,k=divmod(int(action),5);a,b=divmod(pair,n)
                        if a>=b:continue
                        output=step(a,b,k,x,p.mask)
                        if signed(output,p.mask) in known:continue
                        instructions[idx].append((a,b,k))
                        live[idx]=x+(output,)
                        active.append(idx)
                        break
    return [Solution(tuple(gates),closest(x,p)) for gates,x,(p,k) in zip(instructions,live,requests,strict=True)]

def run(args):
    torch.set_num_threads(1)
    if not 1<=args.limit<=9:raise ValueError('bound')
    args.out.mkdir(exist_ok=True,parents=True)
    cases=select(args.source,args.start,args.stop,'mixed',args.count)
    manifest=hashlib.sha256(''.join(k for k,*_ in cases).encode()).hexdigest()
    config={k:getattr(args,k) for k in ('start','stop','count','conflicts','limit','initial','batch','rounds','seed')}
    marker=digest([fingerprint(),*[sha(Path(__file__).with_name(k+'.py')) for k in ('exact','advice','shrink')]])
    info=dict(manifest=manifest,split='mixed',settings=config,code=marker,scratch=sha(args.policy))
    dest=args.out/'report.json'
    if dest.exists():
        report=json.loads(dest.read_text())
        if any(report[k]!=v for k,v in info.items()):raise ValueError('updated conditions')
    else:report=dict(info,arms={})
    policy=Policy(args.policy)
    requests=[(p,min(args.limit,max(0,len(a.gates)-1))) for _,_,_,p,a in cases]
    cache={}
    for variant in args.variants:
        name='sat-'+variant
        if name in report['arms']:continue
        rule='cold' if variant=='cold' else 'heuristic' if variant=='heuristic' else 'learned'
        label='both' if rule=='heuristic' else variant
        t=time.process_time();w=time.monotonic()
        if rule not in cache:
            proposals=([None]*len(cases) if rule=='cold' else hints(requests,
                       'contract' if rule=='heuristic' else policy,seed=args.seed))
            cache[rule]=(proposals,time.process_time()-t,time.monotonic()-w)
        priors,prep,elapsed=cache[rule]
        trials=[];stats=Counter();records=[];scost=swall=0.
        for i in range(0,len(cases),32):
            path=args.out/(name+'-part-%04d.json'%i)
            ident=digest([info,variant,i])
            if path.exists():
                block=json.loads(path.read_text())
                if block['identity']!=ident:raise ValueError('wrong block')
            else:
                part=[]
                t=time.process_time();w=time.monotonic()
                for j in range(i,min(i+32,len(cases))):
                    tag,seed,_,p,old=cases[j]
                    k=requests[j][1];hint=priors[j]
                    result,summary=bounded(p,k,hint=hint,policy=label,seed=args.seed+j,
                                     conflicts=args.conflicts,initial=args.initial,
                                     batch=args.batch,max_rounds=args.rounds)
                    summary['hint_valid']=hint is not None and refutations(p,hint)==0
                    if result:result.verify(p)
                    prog=[result.gates,result.roots] if result else None
                    part.append(([tag,seed,old.charge(),result.charge() if result else old.charge(),
                                  summary['calls'],prog],summary))
                block=dict(identity=ident,items=part,cpu=time.process_time()-t,wall=time.monotonic()-w)
                write(path,block)
            scost+=block['cpu'];swall+=block['wall']
            for row,q in block['items']:
                stats.update([q['status']])
                stats.update(calls=q['calls'],rows=q['rows'],conflicts=q['conflicts'],hint_valid=int(q['hint_valid']),
                        cheaper=int(row[3]<row[2]),worse=int(row[3]>row[2]),saved=max(0,row[2]-row[3]),
                        cost=row[2],rescue=int(q['status']=='sat' and not q['hint_valid']),
                        support=int(q.get('lower',False)))
                trials.append(q);records.append(row)
            if not i%128:print(variant,len(records),stats['sat'],stats['unknown'],round(scost,2),flush=True)
        if len(records)!=len(cases):raise ValueError('missing question')
        write(args.out/(name+'.json'),records)
        write(args.out/(name+'-proofs.json'),trials)
        summary=dict(stats,n=len(cases),cpu=scost,wall=swall,prior_cpu=prep,prior_wall=elapsed,
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     nominal=1.-(stats['cost']-stats['saved'])/stats['cost'],
                     answers=digest(records),queries=digest(trials))
        report['arms'][name]=summary
        write(dest,report)
        print('complete',variant,summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','policy','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=400,stop=590,count=512,limit=7,conflicts=720,initial=12,batch=6,
                    rounds=32,seed=391).items():
        p.add_argument('--'+k,type=int,default=v)
    choices=['cold','both','heuristic','phase','witness']
    p.add_argument('--variants',nargs='+',default=choices,choices=choices)
    run(p.parse_args())
