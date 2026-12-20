"""Collect exact counterexamples to solutions of partially observed joint problems.

A bit represents one assignment to all divisors. A refutation is checked
against the original complete joint relation. The comparison group reveals
the same number of previously hidden rows chosen at random, never a common
subsample of visible rows. The complete witness remains feasible in both.
"""
from pathlib import Path
from collections import Counter
import json,argparse,random,time,hashlib,resource
import torch
from trial import select
from operand import Policy,fingerprint
from specification import Problem,Solution,residual
from search import solve
from rollout import write,digest
from package import sha

def initial(p,tag,fraction):
    n=p.mask.bit_count()
    if p.mask!=((1<<n)-1) or not 0<fraction<1:raise ValueError('sampling')
    rng=random.Random(int(tag,16)+1709)
    return sum(1<<i for i in rng.sample(range(n),max(2,int(n*fraction))))

def reveal(p,known):
    if known&~p.mask:raise ValueError('unknown coordinates')
    return Problem(p.inputs,tuple(x|(p.mask^known) for x in p.allowed),p.mask)

def refute(p,plan):
    a,b=plan.run(p)
    u,v=residual(p.allowed,a)
    return p.mask^((u&~b)|(v&b))

def sample(bits,n,seed):
    if n==0:return 0
    keys=[i for i in range(bits.bit_length()) if bits>>i&1]
    return sum(1<<i for i in random.Random(seed).sample(keys,min(len(keys),n)))

def mine(data,model,cfg):
    known=[initial(p,k,cfg['fraction']) for k,_,_,p,_ in data]
    req=[(reveal(p,x),min(cfg['limit'],len(a.gates))) for (_,_,_,p,a),x in zip(data,known)]
    rows,counts=solve(req,model,beam=cfg['beam'],limit=cfg['limit'])
    result={}
    for (key,seed,kind,p,a),x,(q,_),programs,n in zip(data,known,req,rows,counts,strict=True):
        records=[];bad=full=0
        for ans in programs:
            error=refute(p,ans.verify(q))
            if error&x:raise ArithmeticError('unsound partial proof')
            if not error:
                full+=1
                continue
            records.append([ans.gates,ans.roots])
            bad|=error
        z=sample(bad,cfg['witnesses'],int(key,16)+543)
        r=sample(p.mask^x,z.bit_count(),int(key,16)+3881)
        if z.bit_count()!=r.bit_count():raise ArithmeticError('unequal observations')
        result[key]=dict(known=x,counterexample=z,random=r,expanded=n,wrong=records,valid=full,
                         errors=bad.bit_count(),seed=seed,kind=kind)
    return result

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    t=time.process_time();w=time.monotonic()
    cfg={k:getattr(args,k) for k in ('start','stop','count','group','limit','beam','fraction','witnesses')}
    if not 1<=args.witnesses<=64 or args.count<1 or not 2<=args.limit<=10:raise ValueError('budget')
    data=select(args.source,args.start,args.stop,'fit',args.count)
    if any(q[2] in ('mix','blend') for q in data):raise ValueError('unseen family in training pool')
    model=('contract',1,Policy(args.policy))
    meta=dict(cfg=cfg,program=sha(Path(__file__)),features=fingerprint(),policy=sha(args.policy),
              fit=digest([r[0] for r in data]),families=Counter(r[2] for r in data))
    print('fit',meta,flush=True)
    table={};stats=Counter();cpu=wall=0.
    for offset in range(0,len(data),args.group):
        dest=args.out/('replay-%05d.json'%offset)
        tasks=data[offset:offset+args.group]
        if dest.exists():
            batch=json.loads(dest.read_text())
            if batch['meta']!=meta:raise ValueError('wrong replay version')
        else:
            c=time.process_time();tic=time.monotonic()
            values=mine(tasks,model,cfg)
            batch=dict(meta=meta,output=values,cpu=round(time.process_time()-c,6),
                       wall=round(time.monotonic()-tic,6))
            write(dest,batch)
        if list(batch['output'])!=[r[0] for r in tasks]:raise ValueError('task mismatch')
        table.update(batch['output'])
        for item in batch['output'].values():
            stats.update(n=1,expanded=item['expanded'],distinct_refutations=len(item['wrong']),
                         has_error=int(bool(item['errors'])),has_full=int(item['valid']>0),
                         observed=item['known'].bit_count(),revealed=item['counterexample'].bit_count(),
                         same=item['random']==item['counterexample'] and bool(item['random']),
                         exhaustive_errors=item['errors'])
        cpu+=batch['cpu'];wall+=batch['wall']
        print('refutations',len(table),stats['has_error'],stats['has_full'],round(cpu,3),flush=True)
    report=dict(meta=meta,stats=stats,labels=digest(table),cpu=cpu,wall=wall,
                process_cpu=time.process_time()-t,process_wall=time.monotonic()-w,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(args.out/'labels.json',table)
    write(args.out/'report.json',report)
    print('complete',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['source','policy','out']:p.add_argument(key,type=Path)
    for key,x in dict(start=0,stop=560,count=8192,group=256,limit=7,beam=3,witnesses=6).items():
        p.add_argument('--'+key,type=int,default=x)
    p.add_argument('--fraction',type=float,default=.35)
    run(p.parse_args())
