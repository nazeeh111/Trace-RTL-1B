"""Test learned extraction from a common set of equivalent parent circuits.

Give both arms access to all anchors and each analytic refinement. Charge
each inference to that arm. Timing and proofs are separate experiments.
"""
from fit import HERE, torch, Path, np, cpu, json, recover, digest, check, infer
from compare import replay, cap_seconds, perturb
from lessons import decode
from pins import checked_corpus
from portable import load
from crossover import combine, best_path
import hashlib
import time
import resource
import argparse
import collections


def coverage(s,anchors):
    check(len(anchors)>0,'no anchors')
    return min(((s.update(x)[0],x) for x in anchors),key=lambda z:z[0])


def preference(s,plan):
    # Independent single-instruction local changes supply the analytic
    # ranking under exactly the same hardware actions.
    _,_,delta,_=s.update(plan)
    return -(delta.astype(float))


def explore(s,anchors,model,*,steps=12,seed=941,cross=False,limit=None):
    """First pass at each anchor, then biased and randomized refinements.

    A fixed program count controls proposal opportunities. A separate CPU
    treatment allows any completed iteration up to the common limit.
    """
    check(steps>0 and (limit is None or limit>0),'budget')
    t=cpu()
    rng=np.random.default_rng(seed)
    candidates=[(s.update(x)[0],x) for x in anchors]
    value,x=min(candidates,key=lambda k:k[0])
    rankings={}
    initial=value
    history=[]
    used=0.
    over=None
    calls=0
    completions=0
    first_value=None
    at=0
    n=len(candidates)
    for k in range(steps if limit is None else 512):
        y=candidates[k%n][1]
        if k<n:
            trial=y
        elif k==n:
            if model is None:
                trial=s.update(x,2,power=.75)[1]
            else:
                trial,score,_=infer(model,s,x)
                rankings['logits']=score
                calls+=1
            first_value=s.update(trial)[0]
        elif k<4*n+1:
            j=k-n-1
            prev=candidates[j%n][1]
            trial=s.update(prev,2,power=(.4,.8,1.2)[j//n])[1]
        else:
            trial=perturb(s,x if k%6<4 else y,k,rng)
        if cross and k>=n:
            if model is None and 'logits' not in rankings:rankings['logits']=preference(s,x)
            score=rankings['logits']
            if k%4==1:
                v,new=best_path(s,x,trial,rng.random(len(x)))
            else:
                v,new=combine(s,x,trial,score)
            if v<min(value,s.update(trial)[0]):trial=new
        a,z=s.descend(trial,first=-1 if k<=4*n or k%2 else 1)
        elapsed=cpu()-t
        if limit is not None and elapsed>limit:
            over=k
            break
        completions+=1
        used=elapsed
        if k<n:candidates[k]=(a,z)
        if a<value:
            value=a
            x=z
            at=k+1
            history.append((at,int(value)))
    elapsed=cpu()-t
    check(limit is None or used<=limit,'excess credit')
    check(s.update(x)[0]==value,'inconsistent search')
    return x,dict(baseline=initial,steps=completions,budget=limit,cpu=elapsed,credited_cpu=used,
                  last=at,updates=history,discarded=over,calls=calls,proposal=first_value)


def solo(s,x,model):
    t=cpu()
    if model is None:
        y=s.update(x,2,power=.75)[1]
    else:
        y=infer(model,s,x)[0]
    elapsed=cpu()-t
    v,clean=s.descend(y)
    dt=cpu()-t
    return dict(direct=dict(replay(s,y),cpu=elapsed),cleaned=dict(replay(s,clean),cpu=dt))


def rows_for(s,anchors,models,seed,a):
    result={}
    value,x=coverage(s,anchors)
    result['cheapest']=replay(s,x)
    result['first']=replay(s,anchors[0])
    result['teacher']=replay(s,s.goal)
    for key,model in models.items():
        result.update({k+'-'+key:r for k,r in solo(s,x,model).items()})
    for path in a.programs:
        for regime in a.regimes:
            for i,(key,model) in enumerate(models.items()):
                root=regime+'-'+path+'-'+key
                budget=None if regime=='fixed' else cap_seconds(s)*a.factor
                y,trace=explore(s,anchors,model,steps=a.steps,seed=a.seed+seed,
                                cross=path=='cross',limit=budget)
                result[root]=dict(replay(s,y),**trace)
    return result


def summarize(records):
    total={}
    for k in records[0]['outcomes']:
        lhs=[r['outcomes'][k] for r in records]
        key=k.split('-')
        ref='-'.join(key[:-1]+['analytic']) if len(key)>=2 else 'cheapest'
        rhs=[r['outcomes'][ref] for r in records]
        pair=[(l['price'],r['price']) for l,r in zip(lhs,rhs)]
        total[k]=dict(reference=ref,area=sum(x for x,y in pair),against=sum(y for x,y in pair),
                     wins=sum(x<y for x,y in pair),losses=sum(x>y for x,y in pair),
                     mean_gain=sum(1.-x/y for x,y in pair)/len(pair),
                     cpu=sum(x.get('cpu',0.) for x in lhs),steps=sum(x.get('steps',0) for x in lhs),
                     calls=sum(x.get('calls',0) for x in lhs),
                     discarded=sum(x.get('discarded') is not None for x in lhs))
    return total


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    wall=time.monotonic()
    source,teacher=checked_corpus(a.data,a.fold)
    if a.trial:
        check(a.fold=='dev','trial reserved for development')
        source=source[:a.trial]
    models={'analytic':None}
    files={}
    for spec in a.model:
        key,path=spec.split('=',1)
        check(key.isalnum() and key not in models,'model keys must be alphanumeric and unique')
        models[key],precision=load(Path(path))
        files[key]=dict(sha=digest(Path(path)),precision=precision)
    from learn import stamp
    config=dict(models=files,teacher=teacher,corpus=stamp(source),software={k.name:digest(k)
                for k in sorted(HERE.iterdir()) if k.name in (
                'actions.py','lessons.py','compare.py','cost.py','reprice.cpp','generative.py','fit.py',
                'pins.py','portable.py','crossover.py','crossover.cpp','contest.py')},
                steps=a.steps,seed=a.seed,regimes=a.regimes,programs=a.programs,fold=a.fold,factor=a.factor)
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    a.out.mkdir(exist_ok=True,parents=True)
    target=a.out/'config.json'
    if target.exists():check(json.loads(target.read_text())==config,'changed experiment')
    else:target.write_text(json.dumps(config,sort_keys=True,indent=2)+'\n')
    warm=recover(checked_corpus(a.data,'fit')[0][0][2])
    for v in models.values():explore(warm,[warm.seed],v,cross=True,steps=4)
    records=[]
    for seed,root,blob in source:
        dest=a.out/(str(seed)+'.json')
        if not dest.exists():
            s=recover(blob)
            anchors=list(decode(blob).get('anchors',[s.seed]))
            outcome=rows_for(s,anchors,models,seed,a)
            item=dict(config=signature,seed=seed,root=root,n=len(anchors),nodes=s.a.n,cells=s.a.count,
                      outcomes=outcome)
            tmp=dest.with_suffix('.partial')
            tmp.write_text(json.dumps(item,sort_keys=True)+'\n')
            tmp.replace(dest)
        r=json.loads(dest.read_text())
        check((r['config'],r['seed'],r['root'])==(signature,seed,root),'case identity')
        records.append(r)
        if len(records)%20==0:print(len(records),seed,round(cpu()-t,2),flush=True)
    total=summarize(records)
    report=dict(config=config,cases=len(records),summary=total,cpu=cpu()-t,wall=time.monotonic()-wall,
                rss_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    (a.out/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    for key,r in total.items():
        print(key,r['area'],r['against'],r['wins'],r['losses'],round(100*r['mean_gain'],4),
              round(r['cpu'],2),r['steps'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',action='append',required=True)
    p.add_argument('--fold',choices=('dev','validation','transfer'),default='dev')
    p.add_argument('--programs',nargs='+',choices=['plain','cross'],default=['plain','cross'])
    p.add_argument('--regimes',nargs='+',choices=['fixed','capped'],default=['fixed','capped'])
    for k,value in dict(seed=941,steps=16,factor=1.,trial=0).items():
        p.add_argument('--'+k,type=type(value),default=value)
    run(p.parse_args())
