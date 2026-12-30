"""Replay the frozen trial from public, source-free receipts.

The enrollment stamp and target population are separate from the methods
table. Evaluate the registered primary even when an optional method wins.
Do not read or write an upstream design in the public verifier.
"""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from functools import partial
from collections import Counter,defaultdict
import sys,argparse,json
import numpy as np
import roster

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'holdout'))
import receipts as old
from receipts import (require,read,sha,checked,hashed,keep,LOCK,route_checks,encode,
                      read_gz,save)
NAME='transfer'
FROZEN='49d539b1d0b3472ab3f3886a750e684d9166fd5c0d2c3347a87387b9b9c822a5'
SETTINGS='d6fb5c20e157d0c930399f30b0992a1a82f2c4238e9e19f9e95f630b61ec4a37'
STRATA=('primary','additional','lineage','gpu')
HELD=('primary','additional')
STAGES=('first','best','physical')


def locked():
    protocol=checked(HERE/'protocol.json',SETTINGS)
    plans=checked(HERE/'frozen.json',FROZEN)
    info=protocol['outcomes']
    require(len(plans)==160 and len(info['competitors'])==12 and
         set(plans)=={info['primary'],*info['competitors'],*info['ablation'],*info['optional']},
         'frozen method set')
    require(all(len(series)==3 and all(v['trial']==k and v['transfer']==hashed(protocol)
        for v in series) for k,series in plans.items()),'method identity')
    return protocol,dict(LOCK['recipe'],plans=plans)


def participants(index=None,source=HERE):
    protocol,_=locked()
    roster.verify()
    subjects=checked(HERE/'subjects.json',roster.PIN)
    if index is None:index=read(HERE/'enrollment.json')
    require(index['plan']==FROZEN and index['roster']==roster.PIN and
            protocol['cohort']['frontend']==index['frontend'],'population mismatch')
    cases,table,exclusions=[checked(source/(key+'.json'),index[key])
                for key in ('cases','eligibility','exclusions')]
    active={x['id']:x for x in cases}
    require(len(active)==len(cases)==exclusions['selected']==33 and
            len(subjects)==len(table)==exclusions['subjects']==71,'population size')
    result=[]
    for s,z in zip(subjects,table,strict=True):
        ident=s['id']
        k=z['stamp']
        require(k['id']==ident and k['frontend']==index['frontend'] and k['cohort']==index['roster'],
               'screening revision')
        population=s['group'] if s['group']!='processor' else (
                   'primary' if s['category']=='datapath' else 'additional')
        row=dict(id=ident,group=s['category'],population=population,
                 family=s['project'],repository=s['project'])
        case=active.pop(ident,None)
        if not case:
            require(z.get('reason'),'unexplained exclusion')
            row['issue']=z['reason']
        else:
            proof=z['proof']
            b=z['boundary']
            require('reason' not in z and b['unconditional'] and b['defined']
             and set(b['evidence'])=={'ordered','defined','miter'} and all(b['evidence'].values())
             and z['checks']['defined'] and z['checks']['miter'] and proof['sat'] and proof['defined']
             and keep(row,'id group family repository')==keep(case,'id group family repository')
             and case['sha256']==proof['sha256'] and case['top']==proof['top']
             and case['benchmark'] is True,'missing proof')
            row['spec']=b['spec']
        result.append((row,case))
    require(not active and Counter(x['population'] for x,c in result)==dict(
           primary=34,additional=31,lineage=4,gpu=2),'stratum count')
    return result


@contextmanager
def policy():
    protocol,recipe=locked()
    people=participants()
    fp='dev-'+hashed(recipe['plans'])
    routes=partial(route_checks,targeted=False)
    with patch.multiple(old,algorithm=lambda:recipe,ENGINE=fp,roster=lambda _:iter(people),
                      COLLECTIONS={NAME:(None,None,len(people))},route_checks=routes):
        yield protocol,recipe,people


def compile_records(path,layout):
    with policy():
        data=old.bundle(path,layout,NAME)
    data['enrollment']=sha((HERE/'enrollment.json').read_bytes())
    return data


def review(data):
    require(data['name']==NAME and data['enrollment']==sha((HERE/'enrollment.json').read_bytes()),
            'unregistered run')
    with policy() as (plan,recipe,subjects):
        require(data['sessions'] and all(t['tools']==plan['tools'] for t in data['sessions'].values()),
                'implementation environment')
        result=old.review(data)
        for entry,case in subjects:
            if not case:continue
            for m in old.PORTFOLIOS['best8']:
                ref=data['mapped'].get(case['id']+'/references/'+m+'.json')
                if ref and ref['verified']:
                    require(ref['first']['spec']==ref['second']['spec']==entry['spec'],
                           'wrong ordered specification')
    return result


def score(row,arm,stage):
    require(stage in STAGES,'endpoint')
    if not row['enrolled']:return 0.
    if row.get('pending'):return None
    if not row['qualified']:return 0.
    rec=row['observed'].get(arm)
    if rec is None:return None
    if stage=='physical':
        if rec.get('pending_layout'):return None
        y=rec['routed_gain']
    else:y=rec[stage]['gains']['best8']
    require(0<=y<1,'invalid gain')
    return y*100


def aggregate(observations):
    """Mean per repository inside connected family, then per family."""
    by=defaultdict(lambda:defaultdict(list))
    for row,x in observations:
        by[row['family']][row['repository']].append(x)
    return {k:float(np.mean([np.mean(xs) for xs in by[k].values()])) for k in sorted(by)}


def estimate(numbers):
    require(numbers,'empty population')
    x=np.asarray(list(numbers.values()))
    average=x.mean()
    result=dict(families=len(x),mean=float(average))
    if len(x)>1:
        rng=np.random.Generator(np.random.PCG64(3159))
        boot=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(1)
        leave=(x.sum()-x)/(len(x)-1)
        result.update(interval=np.quantile(boot,[.025,.975]).tolist(),
            leave_one_out=dict(zip(numbers,leave.tolist(),strict=True)))
    return result


def contrast(rows,left,right=None,stage='best'):
    group=[]
    pending=[]
    for row in rows:
        x=score(row,left,stage)
        y=score(row,right,stage) if right else 0.
        if x is None or y is None:
            pending.append(row['id'])
            continue
        group.append((row,x-y))
    result=dict(population=len(rows),paired=len(group),pending=pending)
    if pending or not group:return result
    counts=Counter('wins' if x>0 else 'losses' if x<0 else 'ties' for r,x in group)
    result.update(wins=counts['wins'],losses=counts['losses'],ties=counts['ties'],
           difference=estimate(aggregate(group)))
    return result


def report(records,arms=None):
    protocol,recipe=locked()
    objectives=protocol['outcomes']
    primary=objectives['primary']
    chosen=arms or list(recipe['plans'])
    require(set(chosen)<=set(recipe['plans']) and len(chosen)==len(set(chosen)),'comparison subset')
    output={}
    for key in STRATA:
        pop=[q for q in records['rows'] if q['population']==key]
        block=dict(total=len(pop),enrolled=sum(x['enrolled'] for x in pop),
                   pending=[r['id'] for r in pop if r.get('pending')],
                   qualified=sum(x.get('qualified',False) for x in pop),comparisons={})
        output[key]=block
        for stage in STAGES:
            methods={}
            for k in chosen:
                item=contrast(pop,k,None,stage)
                if k!=primary:item['primary_minus_method']=contrast(pop,primary,k,stage)
                methods[k]=item
            block['comparisons'][stage]=methods
            # Strongest complete single method under the registered budget.
            rivals=objectives['competitors'][:5]
            if all(m in methods and 'difference' in methods[m] for m in rivals):
                best=max(rivals,key=lambda m:methods[m]['difference']['mean'])
                block[stage+'_classical']=best
            if not block['pending']:
                valid=[r for r in pop if r.get('qualified')]
                if valid:block[stage+'_qualified']={m:contrast(valid,m,None,stage) for m in chosen}
    return dict(samples=output,primary=primary,cpu=records['costs'],trials=chosen)


def run(a):
    if a.build:
        data=compile_records(a.build,a.routes)
        review(data)
        save(a.archive,data)
    rec=review(read_gz(a.archive))
    info=report(rec,a.arms)
    print('verified',len(rec['rows']),rec['stamp'],rec['costs'])
    for k,z in info['samples'].items():
        print(k,z['total'],'enrolled',z['enrolled'],'qualified',z['qualified'],'pending',len(z['pending']))
        for arm,v in z['comparisons']['best'].items():
            if 'difference' in v:print(' ',arm,v['difference']['mean'],'wins',v['wins'])
    if a.summary:save(a.summary,dict(results=info,observations=rec))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    for k in ('build','routes','summary'):p.add_argument('--'+k,type=Path)
    p.add_argument('--arms',nargs='+')
    run(p.parse_args())
