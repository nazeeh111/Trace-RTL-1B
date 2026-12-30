"""Compute equal-budget calls, failed timing, coverage, size and CPU cost.

Only completed records have implementation costs. Incomplete studies
are rejected. An unconstrained log file is never copied into a bundle.
The optional progress log supplies cumulative timing for the secondary
study whose measurement archive otherwise excludes wall-clock times.
"""
from bundle import (sha,canonical,feed,require,sqlite3,zlib,Path,argparse,math,json)


def rows(path):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        return [json.loads(zlib.decompress(b)) for b, in db.execute('select item from records order by idx')]
    finally:db.close()


def timely(v):return v.get('area',0)>0 and v['slack']>=0


def policy(group,k):
    budget=len(group[0]['nominated'][k]) if 'nominated' in group[0] else 1
    slots=aliases=late=failed=above=improved=missing=0
    savings=[]
    for r in group:
        if budget>1:ids=r['nominated'][k]
        else:ids=[r['selection'][k]] if r['selection'][k] else []
        require(len(ids)<=budget,'budget')
        values=[r['metrics'][h] for h in ids]
        ref=r['metrics'][r['reference']]
        passing=[v['area'] for v in values if timely(v)]
        slots+=len(ids)
        aliases+=len(ids)-len(set(ids))
        late+=sum(not timely(v) for v in values)
        missing+=int(not ids)
        failed+=int(not passing)
        above+=int(bool(passing) and timely(ref) and min(passing)>=ref['area'])
        gain=0.
        if passing and timely(ref):gain=max(0.,100.*(1.-min(passing)/ref['area']))
        improved+=int(gain>0)
        savings.append(gain)
    return dict(at_most=budget,submitted=slots,alias_slots=aliases,timing_misses=late,
       parents_without_submission=missing,parents_without_timely_submission=failed,
       timely_without_positive_gain=above,improved=improved,mean=math.fsum(savings)/len(savings))


def count(group):
    calls=[v for r in group for v in r['metrics'].values()]
    require(all(r['metrics'].keys()==r['proof'].keys() for r in group),'missing proof')
    require(all(v['area']>0 and math.isfinite(v['slack']) for v in calls),'missing map')
    result=dict(parents=len(group),measured=len(calls),proofs=len(calls),missing=0,
                timing_misses=sum(not timely(v) for v in calls))
    first=group[0]
    if 'reference' in first:
        result['ineligible_reference']=sum(not timely(v['metrics'][v['reference']]) for v in group)
    labels=first.get('nominated',first.get('selection',{}))
    if labels:result['methods']={k:policy(group,k) for k in labels}
    return result


def log_cost(path,group):
    observed=[]
    for line in path.read_text().splitlines():
        f=line.split()
        if len(f)!=8 or not f[0].isdigit():continue
        r=group[len(observed)]
        require((int(f[0]),f[1],int(f[2]),int(f[3]),int(f[4]))==
                (r['i'],r['family'],r['width'],len(observed)+1,len(r['metrics'])),'crossed log')
        observed.append((float(f[5]),float(f[6]),int(f[7])))
    require(len(observed)==len(group) and all(a[0]<b[0] for a,b in zip(observed,observed[1:])),
            'incomplete or resumed log')
    t,w,p=observed[-1]
    return dict(cpu=t,wall=w,peak_kib=p)


def run(a):
    studies={}
    seconds={}
    for k,n in [('train',160),('dev',36),('fixed',32),('transfer',99),('remap',24)]:
        data=rows(a.scratch/(k+'.sqlite'))
        require(len(data)==n,'incomplete '+k)
        studies[k]=count(data)
        if not all('cpu' in r for r in data):continue
        t=seconds[k]=dict(cpu=round(math.fsum(r['cpu'] for r in data),5))
        if k=='transfer':
            for name in ('proof','implementation'):
                t[name+'_cpu']=round(math.fsum(r['cost'][name] for r in data),5)
            t['planning_cpu']=round(math.fsum(r['planning'] for r in data),5)
        elif 'generation' in data[0]:
            t['generation_and_proof_cpu']=round(math.fsum(r['generation'] for r in data),5)
    crossed=a.scratch/'crossed'/'crossed.json.gz'
    if crossed.is_file():
        data=feed(crossed)['records']
        require(len(data)==24,'incomplete crossed study')
        studies['crossed']=count(data)
        if a.crossed_log:seconds['crossed']=log_cost(a.crossed_log,data)
    transport=a.scratch/'transport'/'transport.json.gz'
    if transport.is_file():
        data=feed(transport)['records']
        require(len(data)==24,'incomplete carry-state study')
        studies['transport']=count(data)
        if a.transport_log:seconds['transport']=log_cost(a.transport_log,data)
    hybrid=a.scratch/'hybrid'/'hybrid.json.gz'
    if hybrid.is_file():
        data=feed(hybrid)['records']
        require(len(data)==24,'incomplete hybrid study')
        studies['hybrid']=count(data)
        if a.hybrid_log:seconds['hybrid']=log_cost(a.hybrid_log,data)
    extra=a.scratch/'paired'/'paired-transfer.json.gz'
    if extra.is_file():
        data=feed(extra)['records']
        require(len(data)==48,'incomplete conditional transfer')
        studies['paired']=count(data)
        if a.paired_log:seconds['paired']=log_cost(a.paired_log,data)
    factorial=a.scratch/'factorial'/'factorial.json.gz'
    if factorial.is_file():
        cells=feed(factorial)['observations']
        require(len(cells)==24 and all(len(group)==4 for group in cells),'paired interfaces')
        studies['factorial']=dict(count([r for group in cells for r in group]),base_sources=len(cells))
    isolation=a.scratch/'singletons'/'singletons.json.gz'
    if isolation.is_file():
        checks=feed(isolation)
        groups=[dict(metrics=r['metrics'],proof=r['proof']) for values in checks['groups'].values() for r in values]
        studies['singletons']=count(groups)
        require(studies['singletons']['measured']==checks['measurements'],'singleton count')
    weights={p.name:dict(sha=sha(p.read_bytes()),bytes=p.stat().st_size)
             for p in (a.scratch/'final').glob('*.safetensors')}
    require(len(weights)==16,'incomplete predictors')
    if extra.is_file():
        for p in (a.scratch/'switch').glob('*.safetensors'):
            weights[p.name]=dict(sha=sha(p.read_bytes()),bytes=p.stat().st_size)
        require(len(weights)==23,'incomplete pairwise models')
    if (a.scratch/'completion'/'assignment.json.gz').is_file():
        for p in (a.scratch/'matched').glob('*.safetensors'):
            weights[p.name]=dict(sha=sha(p.read_bytes()),bytes=p.stat().st_size)
        require(len(weights)==28,'incomplete aligned controls')
        for panel in ('original','hybrid'):
            tables=feed(a.scratch/'completion'/(panel+'.json.gz'))['groups']
            for split,data in tables.items():
                row=count(data)
                row['reused']=sum(r['reused'] for r in data)
                row['additional_maps']=row['measured']-row['reused']
                studies['complete_'+panel+'_'+split]=row
    doc=dict(studies=studies,timing=seconds,weights=weights)
    signature=sha(canonical(dict(studies=studies,weights=weights)))
    doc['observations']=signature
    a.out.write_bytes(canonical(doc)+b'\n')
    for k,v in studies.items():
        print(k,v['parents'],v['measured'],v['timing_misses'],seconds.get(k))
    print(signature)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scratch',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--crossed-log',type=Path,help='optional uninterrupted crossed.py stdout')
    p.add_argument('--transport-log',type=Path,help='optional uninterrupted transport_trial.py stdout')
    p.add_argument('--hybrid-log',type=Path,help='optional uninterrupted hybrid_trial.py stdout')
    p.add_argument('--paired-log',type=Path,help='optional uninterrupted pair_trial.py transfer stdout')
    run(p.parse_args())

