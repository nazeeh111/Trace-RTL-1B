"""Measure proposals, deterministic rewrites and matched CPU search.

This is a technology-specific search over mapped gates. No STA or ABC
feedback enters the loop. A proof and implementation gate is separate.
Invoke as a standalone script to avoid legacy imports with the same name.
"""
from fit import torch, read_model, Path, check, cpu, json, np, digest, infer, recover
from compare import flow, replay, corpus, perturb, cap_seconds
from paths import moments
import argparse
import time
import resource
import hashlib


def context(s,model,start):
    if model is None:
        # The same exact local edit costs are available to the analytic arm.
        _,_,delta,_=s.update(start)
        penalty=delta-np.minimum.reduceat(delta,s.offset[1:-1])[s.owner-1]
        same=s.pack(start)[s.owner]==np.arange(s.a.count)
        return flow(s,start),(.4*same-1.5*penalty)
    return infer(model,s,start)[:2]


def guided(s,score,paths=2):
    # Cost one coupled sweep and keep the best complete interval.
    expectation,_,price,y=moments(s,score,paths=paths)
    check(s.update(y)[0]==price and price<=expectation+1.e-5,'best interval')
    return y


def bias(s,z):
    # Penalize lower-ranked options while retaining hard cost comparisons.
    peak=np.maximum.reduceat(z,s.offset[1:-1])
    return np.minimum(6.,peak[s.owner-1]-z).astype('f')


def sweep(s,policy,start,seed,*,strategy='path',bounded=False,steps=12,budget=1.):
    """One prediction, then every search uses deterministic local repair.

    Account for model execution, all probes and every exact cleanup.
    A candidate completed beyond the limit never updates the incumbent.
    Reapply this same accounting policy to analytic steering.
    """
    check(strategy in ('path','bias','flow','policy'),'search program')
    limit=cap_seconds(s)*budget if bounded else None
    t=cpu()
    rng=np.random.default_rng(seed)
    best=s.update(start)[0]
    selection=start
    consumed=0
    done=0
    accepted=[]
    timeouts=[]
    proposals=0
    cache={}
    stage=None
    for step in range(512 if bounded else steps):
        if step==0:trial=start
        elif step==1:
            trial,scores=context(s,policy,start)
            cache['scores']=scores
        elif (strategy=='path' and step<5):
            trial=guided(s,cache['scores']/[.65,1.,.32][step-2],1+int(step==2))
        elif (strategy=='bias' and step<6):
            if 'penalty' not in cache:cache['penalty']=bias(s,cache['scores'])
            scale=[.35,.75,.20,1.1][step-2]
            trial=s.update(selection if step%2 else start,1 if step%2 else -1,
                           cache['penalty']*scale)[1]
        elif step<5:
            trial=s.update(selection,2,power=[1.,.5,1.2][step-2])[1]
        else:
            trial=perturb(s,selection if step%5<3 else start,step,rng)
        proposals+=1
        value,candidate=s.descend(trial,first=-1 if step<5 or step%2 else 1)
        elapsed=cpu()-t
        if bounded and elapsed>limit:
            timeouts.append(step)
            break
        done+=1
        consumed=elapsed
        if value<best:
            best=value
            selection=candidate
            stage=step
            accepted.append([step,value])
    elapsed=cpu()-t
    if bounded:check(consumed<=limit,'overshoot credit')
    check(s.update(selection)[0]==best,'search replay')
    return selection,dict(cpu=elapsed,budget=limit,spent=consumed,steps=done,started=proposals,
                          discarded=timeouts,selected=stage,trajectory=accepted)


def diagnostics(s,seed,models,a):
    arms={}
    def add(key,plan,stats):
        arms[key]=dict(replay(s,plan),**stats)
    add('source',s.seed,{})
    add('offline',s.goal,{})
    t=cpu()
    base=s.descend(s.seed)[1]
    add('cleanup',base,dict(cpu=cpu()-t))
    for key,model in models.items():
        if not a.timed_only:
            begin=cpu()
            raw,logits=context(s,model,s.seed)
            infer_time=cpu()-begin
            for k,emit in [('direct',lambda:raw),('interval',lambda:guided(s,logits))]:
                begin=cpu()
                plan=emit()
                elapsed=infer_time+cpu()-begin
                add(key+'-'+k,plan,dict(cpu=elapsed))
                begin=cpu()
                clean=s.descend(plan)[1]
                add(key+'-'+k+'-clean',clean,dict(cpu=elapsed+cpu()-begin))
        for strategy in a.strategies:
            for limited in ([True] if a.timed_only else [False,True]):
                if not limited and not a.steps:continue
                label=('capped' if limited else 'fixed')+'-'+key+'-'+strategy
                plan,info=sweep(s,model,s.seed,seed+421,strategy=strategy,bounded=limited,
                                steps=a.steps,budget=a.factor)
                add(label,plan,info)
    return arms


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wall=time.monotonic()
    t=cpu()
    rows,teacher=corpus(a.data,a.fold)
    models={'analytic':None}
    weights={}
    for pair in a.model:
        k,v=pair.split('=',1)
        check(k and k not in models,'duplicate model')
        models[k]=read_model(v)
        weights[k]=digest(v)
    data=hashlib.sha256()
    for i,r,x in rows:
        data.update(str(i).encode())
        data.update(r.encode())
        data.update(hashlib.sha256(x).digest())
    config=dict(teacher=teacher,fold=a.fold,data=data.hexdigest(),weights=weights,
                cap_factor=a.factor,fixed_steps=a.steps,strategies=a.strategies,timed_only=a.timed_only,
                code={p:digest(Path(__file__).with_name(p)) for p in [
                    'paths.cpp','paths.py','demand.py','compare.py','search.py','generative.py','fit.py']})
    check('flow' in a.strategies,'must include analytic flow')
    a.out.mkdir(exist_ok=True,parents=True)
    configfile=a.out/'config.json'
    if configfile.exists():check(json.loads(configfile.read_bytes())==config,'changed contest')
    else:configfile.write_text(json.dumps(config,sort_keys=True,indent=2)+'\n')
    warm=recover(corpus(a.data,'fit')[0][0][2])
    for model in models.values():guided(warm,context(warm,model,warm.seed)[1])
    records=[]
    for seed,root,blob in rows:
        path=a.out/f'{seed}.json'
        if not path.exists():
            s=recover(blob)
            arms=diagnostics(s,seed,models,a)
            tmp=path.with_suffix('.stage')
            item=dict(seed=seed,root=root,choices=s.a.count,classes=s.a.n,results=arms)
            tmp.write_text(json.dumps(item,sort_keys=True)+'\n')
            tmp.replace(path)
        item=json.loads(path.read_bytes())
        check(item['seed']==seed and item['root']==root,'wrong receipt')
        records.append(item['results'])
        if len(records)%20==0:print('cases',len(records),round(cpu()-t,4),flush=True)
    summary={}
    for key in records[0]:
        kind=key.split('-')[0]
        ref=(kind+'-analytic-flow') if kind in ('capped','fixed') else 'cleanup'
        values=np.array([r[key]['price'] for r in records])
        diff=values-np.array([r[ref]['price'] for r in records])
        summary[key]=dict(price=int(values.sum()),wins=int((diff<0).sum()),losses=int((diff>0).sum()),
                          cpu=sum(r[key].get('cpu',0.) for r in records),
                          steps=sum(r[key].get('steps',0) for r in records),
                          reference=ref)
        print(key,summary[key],flush=True)
    result=dict(config=config,summary=summary,cases=len(records),cpu=cpu()-t,wall=time.monotonic()-wall,
                peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    (a.out/'report.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',action='append',default=[])
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--factor',type=float,default=1.)
    p.add_argument('--fold',choices=('dev','validation','transfer'),default='dev')
    p.add_argument('--strategies',nargs='+',default=['flow','path','bias'])
    p.add_argument('--timed-only',action='store_true')
    run(p.parse_args())
