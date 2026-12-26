"""Diagnostic cell prices. Formal checks and implementation are separate.

All outcomes include all assigned sources. Preserve first emissions, action
digests, deterministic cleanup and equal CPU ceiling searches independently.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import sqlite3
import resource
import time

from fit import torch, read_model, split
from generative import recover, infer, prepare, cat, decode_scores
from actions import check, digest, LIB_HASH, HERE, INV, UNIT, np, cpu
from lessons import decode


def corpus(path, fold, stop=1200):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        config=json.loads(db.execute('select value from config where id=0').fetchone()[0])
        check(config['library']==LIB_HASH,'wrong library')
        for k,v in config['algorithm'].items():
            check(k in ['actions.py','lessons.py','cost.py','reprice.cpp','multiple.py','splice.py']
                  and digest(HERE/k)==v,'teacher version mismatch')
        kind='train' if fold in ('fit','dev') else fold
        rows=db.execute('select seed,root,example from derived where fold=? and seed<? order by seed',
                        (kind,stop)).fetchall()
        overlap=db.execute("""select count(*) from (
          select root from derived where fold!='duplicate' group by root having count(distinct fold)>1
          union all
          select structure from derived where fold!='duplicate' group by structure having count(distinct fold)>1)""").fetchone()
        check(overlap==(0,),'improper split')
        if fold in ('fit','dev'):rows=split(rows)[int(fold=='dev')]
        check(rows,'empty fold')
        return rows,config


def replay(s, plan):
    # Python implementation with integer charge and signed input counts.
    passed=s.pack(plan)
    refs=[0]*(s.a.n*2)
    for lit in s.out:refs[lit]+=1
    used=[]
    total=0
    for i in reversed(range(1,s.a.n)):
        if not (refs[2*i] or refs[2*i+1]):continue
        op=s.ops[passed[i]].tolist()
        phase,price,arity=op[:3]
        total+=price+INV*int(refs[2*i+1-phase]>0)
        used.append((i,int(passed[i])))
        for lit in op[3:3+arity]:
            check(0<=lit<2*i,'cycle')
            refs[lit]+=1
    actual,_,_,freq=s.update(plan)
    check(actual==total and np.array_equal(freq[2:],refs[2:]),'reachable cell mismatch')
    return {'price':total, 'program':hashlib.sha256(np.asarray(used,dtype='<i4').tobytes()).hexdigest()}


def flow(s,base):
    return s.update(base,2,power=.75)[1]


def perturb(s,plan,i,rng):
    noise=np.float32(rng.standard_normal(s.a.count)*[.6,1.,2.,.4][i%4])
    return s.update(plan,1 if i%2 else -1,noise)[1]


def ranked(s,plan):
    """Unconditional model proposals may worsen area. Charge the full outcome."""
    best,clean=s.descend(plan)
    return [plan,clean]


def cap_seconds(s):
    return .004+.000012*s.a.count


def timed(s,seed,model=None,cap=None):
    # Both treatments start at the same incumbent. Replace one flow
    # pass with the network and spend any remaining time identically.
    if cap is None:cap=cap_seconds(s)
    rng=np.random.default_rng(seed)
    t=cpu()
    best,plan=s.descend(s.seed)
    if cpu()-t>cap:
        return s.seed,dict(accepted_steps=0,cpu=cpu()-t,limit=cap,initial_timeout=True)
    i=0
    while i<1024:
        if i==0 and model is not None:proposal=infer(model,s,s.seed)[0]
        elif i<4:proposal=s.update(plan,2,power=[.75,1.,.5,1.2][i])[1]
        else:proposal=perturb(s,plan if i%5<3 else s.seed,i,rng)
        amount,trial=s.descend(proposal,first=-1 if i<4 or i%2 else 1)
        if cpu()-t>cap:break
        if amount<best:best,plan=amount,trial
        i+=1
    return plan,dict(accepted_steps=i,cpu=cpu()-t,limit=cap,initial_timeout=False)


def evaluate(s,seed,models,budget):
    cases={}
    def add(name,plan,elapsed=0.,**kw):
        cases[name]=dict(replay(s,plan),cpu=elapsed,**kw)
    def attempt(name,fn):
        t=cpu()
        raw=fn()
        emitted=cpu()-t
        t=cpu()
        _,clean=s.descend(raw)
        cost=cpu()-t
        add(name,raw,emitted)
        add(name+'+clean',clean,emitted+cost)
    attempt('start',lambda:s.seed)
    attempt('flow',lambda:flow(s,s.seed))
    attempt('random',lambda:perturb(s,s.seed,0,np.random.default_rng(13+seed)))
    add('offline_teacher',s.goal)
    for key,net in models.items():
        attempt(key,lambda:infer(net,s,s.seed)[0])
    for key in budget:
        proposal,info=timed(s,seed+191,models[key] if key!='flow' else None)
        add('cpu-'+key,proposal,info.pop('cpu'),**info)
    return cases


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started=time.monotonic()
    start=cpu()
    rows,teacher=corpus(a.data,a.split)
    models={};weights={}
    for name in a.model:
        k,v=name.split('=',1)
        check(k not in models and k not in ('start','flow','random','offline_teacher'),'duplicate')
        weights[k]=digest(v)
        models[k]=read_model(Path(v))
    # Warm all code paths outside the timing interval using one training circuit.
    warm=corpus(a.data,'fit')[0][0]
    sample=recover(warm[2])
    for net in models.values():infer(net,sample,sample.seed)
    sample.descend(sample.seed)
    check(not a.budget or 'flow' in a.budget,'budget requires comparator')
    ident=dict(fold=a.split,teacher=teacher,weights=weights,algorithm=digest(__file__),
               msq_unit=UNIT/1000,budget=a.budget,limit='4 ms + 12 us per legal choice')
    a.out.mkdir(parents=True,exist_ok=True)
    target=a.out/'config.json'
    if target.exists():check(json.loads(target.read_text())==ident,'different experiment')
    else:target.write_text(json.dumps(ident,indent=2,sort_keys=True)+'\n')
    results=[]
    for seed,root,blob in rows:
        path=a.out/f'{seed}.json'
        data=hashlib.sha256(blob).hexdigest()
        if not path.exists():
            s=recover(blob)
            records=evaluate(s,seed,models,a.budget)
            item=dict(seed=seed,root=root,input=data,choices=s.a.count,classes=s.a.n,cases=records)
            tmp=path.with_suffix('.partial')
            tmp.write_text(json.dumps(item,sort_keys=True)+'\n')
            tmp.replace(path)
        item=json.loads(path.read_text())
        check(item['root']==root and item['input']==data,'checkpoint mismatch')
        results.append(item['cases'])
        if len(results)%25==0:print('assessed',len(results),round(cpu()-start,3),flush=True)
    summary={}
    for k in results[0]:
        cost=np.array([x[k]['price'] for x in results])
        ref='cpu-flow' if k.startswith('cpu-') else 'start+clean'
        delta=cost-np.array([x[ref]['price'] for x in results])
        summary[k]=dict(total=int(cost.sum()),wins=int((delta<0).sum()),losses=int((delta>0).sum()),
                          cpu=sum(x[k]['cpu'] for x in results))
        print(k,summary[k],flush=True)
    report=dict(config=ident,summary=summary,count=len(rows),cpu=cpu()-start,wall=time.monotonic()-started,
                peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    (a.out/'report.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','out'):p.add_argument(key,type=Path)
    p.add_argument('--model',action='append',default=[])
    p.add_argument('--budget',nargs='+',default=[])
    p.add_argument('--split',choices=['dev','validation','transfer'],default='validation')
    run(p.parse_args())
