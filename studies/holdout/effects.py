"""Processor-level paired effects with explicit availability and denominators.

Usage: python3 studies/holdout/effects.py cpu.json.gz effects.json.gz
The inputs are portable archives constructed by receipts.py. Gains are
in percentage points. The independent variable for CPU inference is
the repository family, never a retry or optimization slot.
"""
from receipts import (review,read_gz,save,require,PORTFOLIOS,algorithm,Path,Counter,sha,argparse,
                      json,keep,encode)
import math
import itertools
import numpy as np
from collections import defaultdict
from functools import lru_cache
from statistics import fmean

CLASSICAL=('strongword','nolearn','strongsearch','compiler','structural','classic','fixed')
REPORT=('respond','smallresponse','parentresponse','flipresponse','searchresponse','blindresponse',
        'fastresponse','rankresponse','whole','construct','compact','unchanged','int8v2','q25','q35','editor')
STAGES=('first_abc','best_abc','first_best3','best_best3','first_best8','best_best8','routed')
SEED=3159
ZERO=1.e-10


def groups(name,rows):
    """CPU families are preassigned. Legacy rows never join a CPU effect."""
    if name=='cpu':
        primary=[x for x in rows if x['group']=='datapath']
        require(len(primary)==27 and len(rows)==42,'processor denominator')
        yield 'primary',primary
    yield 'all',rows
    if not any(x.get('pending') for x in rows):
        eligible=[x for x in rows if x.get('qualified')]
        if name=='cpu':
            yield 'primary_qualified',[x for x in eligible if x['group']=='datapath']
        yield 'qualified',eligible


def saving(record,arm,stage):
    if record.get('pending'):return None
    if not record.get('eligible'):return 0.
    if stage.endswith('best8') or stage=='routed':
        if not record.get('qualified'):return 0.
    if arm=='oracle':
        allvalues=[saving(record,k,stage) for k in CLASSICAL]
        if any(x is None for x in allvalues):return None
        return max(allvalues)
    obs=record['observed'].get(arm)
    if obs is None:return None
    if stage=='routed':
        if obs.get('pending_layout'):return None
        return 100.*obs['routed_gain']
    slot,route=stage.split('_')
    return 100.*obs[slot]['gains'][route]


@lru_cache(10)
def counts(n):
    gen=np.random.default_rng(SEED)
    v=gen.integers(n,size=(20000,n),dtype=np.int32)
    return np.bincount((v+np.arange(len(v))[:,None]*n).ravel(),minlength=len(v)*n).reshape(-1,n)


def signflip(z):
    observed=math.fsum(z)
    n=len(z)
    # Zero clusters contribute to both signs identically. Retain the
    # registered 20-family threshold, independent of observed sparsity.
    if n<=20:
        values=np.zeros(1)
        for t in z:
            if t!=0.:values=np.concatenate([values+t,values-t])
        method='exact'
        denom=len(values)
        offset=0
        right=int((values>=observed-ZERO).sum())
        two=int((np.abs(values)>=abs(observed)-ZERO).sum())
    else:
        gen=np.random.default_rng(SEED)
        right=two=0
        denom=100000
        offset=1
        method='sampled'
        for i in range(0,denom,5000):
            s=2*gen.integers(0,2,(5000,n),dtype=np.int8)-1
            values=np.einsum('ij,j->i',s,np.array(z))
            right+=int((values>=observed-ZERO).sum())
            two+=int((np.abs(values)>=abs(observed)-ZERO).sum())
    return dict(method=method,draws=2**n if n<=20 else denom,
                nonzero=sum(abs(x)>ZERO for x in z),p_two=(two+offset)/(denom+offset),
                p_upper=(right+offset)/(denom+offset))


@lru_cache(3000)
def clusters(records):
    # Each replicate selects whole families. Reweighting by the number
    # of sampled designs estimates the same mean as the main table.
    g=defaultdict(list)
    for name,v in records:g[name].append(v)
    keys=sorted(g)
    sums=np.array([math.fsum(g[k]) for k in keys])
    sizes=np.array([len(g[k]) for k in keys])
    means=sums/sizes
    omitted={k:(float(sums.sum())-sums[i])/(len(records)-len(g[k]))
             for i,k in enumerate(keys) if len(records)>len(g[k])}
    mult=counts(len(keys))
    rebased=(mult@sums)/(mult@sizes)
    balanced=mult@means/len(keys)
    def interval(z):return np.quantile(z,[.025,.975]).tolist()
    # Report both versions of a family-level test. The first flips
    # entire families in the design-weighted difference. The second
    # gives each family one vote regardless of how many cases it has.
    test=signflip(sums.tolist())
    return dict(families=len(keys),means=dict(zip(keys,means.tolist(),strict=True)),
                balanced=float(means.mean()),omitted=omitted,low=min(omitted.values(),default=None),
                high=max(omitted.values(),default=None),interval=interval(rebased),
                balanced_interval=interval(balanced),signs=test,
                balanced_signs=test if np.all(sizes==sizes[0]) else signflip(means.tolist()))


def paired(rows,left,right=None,inference=False):
    x=[]
    y=[]
    by=[]
    missing=[]
    for i,r in enumerate(rows):
        a=left[i]
        b=right[i] if right is not None else 0.
        if a is None or b is None:
            missing.append(r['id'])
            continue
        x.append(a)
        y.append(b)
        by.append((r['family'],a-b))
    d=[v for _,v in by]
    win=sum(t>ZERO for t in d)
    loss=sum(t<-ZERO for t in d)
    complete=bool(d) and not missing
    result=dict(population=len(rows),n=len(x),pending=missing,complete=complete,
                win=win,loss=loss,tie=len(d)-win-loss,
                mean=fmean(d) if complete else None,partial_mean=fmean(d) if d else None,
                left=fmean(x) if x else None,right=fmean(y) if y else None)
    if complete and inference:result.update(clusters(tuple(by)))
    return result


def info(rows,names):
    summary=Counter()
    screen=Counter()
    for r in rows:
        summary.update(enrolled=int(r['enrolled']),eligible=int(r.get('eligible',False)),
                       qualified=int(r.get('qualified',False)))
        screen.update([r.get('issue','qualified')])
    result=dict(n=len(rows),counts=dict(summary),screen=dict(screen),endpoints={})
    for stage in STAGES:
        columns={k:[saving(r,k,stage) for r in rows] for k in (*names,'oracle')}
        infer=stage in ('first_best8','best_best8','routed')
        standalone={k:paired(rows,v,inference=infer and k=='respond') for k,v in columns.items()}
        rival={k:paired(rows,columns['respond'],v,inference=infer and k in (*REPORT,*CLASSICAL,'oracle'))
               for k,v in columns.items() if k!='respond'}
        ready=[k for k in CLASSICAL if standalone[k]['complete']]
        champions=[]
        if len(ready)==len(CLASSICAL):
            best=max(standalone[k]['mean'] for k in CLASSICAL)
            champions=[k for k in CLASSICAL if standalone[k]['mean']>=best-ZERO]
        result['endpoints'][stage]=dict(arms=standalone,paired=rival,champions=champions,
                missing_classical=[k for k in CLASSICAL if k not in ready],complete=len(ready)==len(CLASSICAL))
    return result



def design_rows(view,names):
    index={(x['id'],x['arm']):x for x in view['physical']}
    for r in view['rows']:
        record=keep(r,'id group family repository enrolled qualified eligible supported issue pending references comparators')
        record['arms']=items={}
        for k in names:
            trial=r['observed'].get(k)
            if trial is None:continue
            info=items[k]=keep(trial,'attempts proposal_cpu verification_cpu actual_verification_cpu '
                                     'overshoot first best routed_gain pending_layout physical')
            info['gains']={stage:saving(r,k,stage) for stage in STAGES}
            log=trial['attempt_log']
            info['attempt_log']=log
            if 'physical' in trial:
                evidence=index[r['id'],trial['physical']]
                info['layout']=keep(evidence,'routed measured reason comparator default candidate portfolio '
                                             'abc_gain saving cpu route_cpu new_route_cpu')
                if evidence['routed']:
                    info['worst_slack']={t:min(w[1] for w in evidence[t])
                                         for t in ('default','candidate','portfolio')}
                    require(min(info['worst_slack'].values())>=0,'routed timing')
                    require(len(evidence['candidate'])==len(evidence['portfolio'])==len(evidence['default'])==2,
                            'unrepeated route')
        yield record


def work(rows,k):
    failures=Counter()
    status=Counter()
    counts=Counter()
    cpu=Counter()
    installed=[]
    placed=[]
    for r in rows:
        info=r['arms'].get(k)
        if not info:continue
        log=info['attempt_log']
        counts.update(cases=1,requested=len(log),overshoot=int(info['overshoot']>ZERO))
        cpu.update(keep(info,'proposal_cpu actual_verification_cpu verification_cpu overshoot'))
        if log:
            cpu.update(first_proposal_cpu=log[0]['proposal_cpu'],
                       first_verification_cpu=log[0]['measured'].get('cpu',0.))
        winner=info['best']
        for slot,e in enumerate(log,1):
            m=e['measured']
            status[e['status']]+=1
            verified=m.get('verified') and m.get('area') is not None
            if not verified:failures[e['cause'] or 'missing measurement']+=1
            elif m['slack']<0:failures['late']+=1
            elif not m['accepted']:failures['no ABC gain']+=1
            elif r.get('qualified') and m['area']>=r['comparators']['best8']['area']:
                failures['ABC only']+=1
            counts.update(verified=int(bool(verified)),reuse=int('shared_verification' in e))
        if info['gains']['best_best8']>0:
            installed.append(winner['slack'])
            counts['from_slot_'+str(winner['selected'])]+=1
            active=log[winner['selected']-1].get('activity',{})
            cells=active.get('cells',{})
            counts['winning_word']+=int(bool(cells))
            counts['winning_guided_call']+=int(bool(active.get('guided')))
            counts['winning_expert_query']+=int(bool(active.get('guided_experts') or active.get('experts')))
            for name,n in cells.items():counts['winning_bits_'+name]+=n
        if 'layout' in info:
            q=info['layout']
            counts.update(layouts=1,placed=int(q['routed']),route_shared=int(info['physical']!=k))
            # Total if this method had to run its complete winning triple.
            cpu.update(physical_alone=q['cpu']-q['new_route_cpu']+q['route_cpu'])
            if q['routed']:placed.append(info['worst_slack']['candidate'])
            else:failures['route '+str(q['reason'])]+=1
    return dict(counts=dict(counts),failures=dict(failures),status=dict(status),costs=dict(cpu),
                min_mapped=min(installed,default=None),min_routed=min(placed,default=None))


def identity(rows,left,right):
    t=Counter()
    different=[]
    for r in rows:
        a,b=[r['arms'].get(k) for k in (left,right)]
        if not a or not b or not a['attempt_log'] or not b['attempt_log']:continue
        t['both']+=1
        submissions=0
        for j,(x,y) in enumerate(zip(a['attempt_log'],b['attempt_log'],strict=True),1):
            u,v=x.get('candidate'),y.get('candidate')
            if u and v:
                t['both_submit_'+str(j)]+=1
                t['same_'+str(j)]+=int(u==v)
            if u==v and u:submissions+=1
        t['same_sequence']+=int(submissions==3)
        if a['gains']['best_best8']>0:
            unchanged=a['best']['result']==b['best']['result']
            t['left_wins']+=1
            t['same_mapped_win']+=int(unchanged)
            if not unchanged:different.append(r['id'])
    return dict(counts=dict(t),distinct=different)


def analyze(view,archive):
    names=list(algorithm()['plans'])
    require(set(names)>=set(CLASSICAL+REPORT),'missing comparators')
    rows=list(design_rows(view,names))
    report=dict(dataset=view['name'],stamp=view['stamp'],evidence=archive,seed=SEED,
             results=rows,actual=view['costs'],gpu_seconds=view['gpu_seconds'],
             budgets={k:work(rows,k) for k in names},
             identities={k:identity(rows,'respond',k) for k in names if k!='respond'},
             populations={key:info(group,names) for key,group in groups(view['name'],view['rows'])})
    return report


def main(a):
    view=review(read_gz(a.archive))
    result=analyze(view,sha(a.archive.read_bytes()))
    if a.compare:
        require(encode(result)==encode(read_gz(a.out)),'changed analysis')
    else:save(a.out,result)
    print(result['dataset'],result['evidence'],sha(a.out.read_bytes()))
    for key,p in result['populations'].items():
        print(key,p['n'],p['counts'])
        for t in ('first_best8','best_best8','routed'):
            item=p['endpoints'][t]
            q=item['arms']['respond']
            print(t,'available',q['n'],'wins',q['win'],'mean',q['mean'],
                  'controls',item['champions'],'incomplete',len(item['missing_classical']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','out'):p.add_argument(k,type=Path)
    p.add_argument('--compare',action='store_true')
    main(p.parse_args())

