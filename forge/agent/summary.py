"""Score fresh development rows and independently re-run eligible proposals."""
import argparse
from collections import Counter
import datetime
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from dev import HERE,one


def reason(gold,row):
    if gold.get('error') or row.get('error'):return 'tool error or timeout'
    if row['src']!=gold['src']:return 'input changed'
    if row['sha']==gold['sha']:return 'copied input'
    if not row.get('sat') or not row.get('eqy'):return 'proof incomplete'
    if gold.get('warnings') or row.get('warnings'):return 'STA warning'
    if gold['slack']<0 or row['slack']<0:return 'timing missed'
    if not 0<row['area']<gold['area']:return 'no area gain'
    return 'eligible'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('profile')
    ap.add_argument('--dir',type=Path,action='append')
    args=ap.parse_args()
    dirs=args.dir or [HERE.parent/f/'designs' for f in ['cpuset','realbench']]
    files={f.stem:f for folder in dirs for f in folder.glob('*.v')}
    p=HERE/args.profile
    rows=[json.loads(line) for line in p.with_suffix('.jsonl').read_text().splitlines()]
    by_key={(r['name'],r['variant']):r for r in rows}
    names=sorted(set(r['name'] for r in rows))
    variants=['1','2','3']
    todo=set()
    for n in names:
        gold=by_key[n,'base']
        for k in variants:
            if reason(gold,by_key[n,k])=='eligible':
                todo.update([(n,'base'),(n,k)])
    t0=datetime.datetime.now(datetime.timezone.utc).isoformat()
    start=time.monotonic()
    with ProcessPoolExecutor(2) as pool:
        jobs=[(files[n],k,True,True) for n,k in sorted(todo)]
        results=list(pool.map(one,jobs))
    rr=resource.getrusage(resource.RUSAGE_CHILDREN)
    replay=dict(start=t0,wall_s=time.monotonic()-start,cpu_s=rr.ru_utime+rr.ru_stime,
                peak_kib=rr.ru_maxrss,rows=results)
    p.with_suffix('.replay.json').write_text(json.dumps(replay,indent=2)+'\n')
    checked={}
    for r in results:
        key=r['name'],r['variant']
        checked[key]=all(r.get(t)==by_key[key].get(t)
                         for t in ['src','sha','area','slack','warnings','sat','eqy','error'])
    summary={}
    for n in names:
        gold=by_key[n,'base']
        result={}
        for k in variants:
            row=by_key[n,k]
            state=reason(gold,row)
            if state=='eligible':
                state='repeated' if checked[n,'base'] and checked[n,k] else 'replay failed'
            gain=100*(1-row['area']/gold['area']) if state=='repeated' else 0
            result[k]={'status':state,'pct':round(gain,6)}
        summary[n]=result
    aggregate={}
    for k in variants:
        selected=[by_key[n,k] for n in names]
        aggregate[k]=dict(mean_pct=mean(summary[n][k]['pct'] for n in names),
                          outcomes=Counter(summary[n][k]['status'] for n in names),
                          inference_cpu_s=sum(r.get('infer_cpu',0) for r in selected),
                          max_inference_cpu_s=max(r.get('infer_cpu',0) for r in selected),
                          max_inference_wall_s=max(r.get('infer',0) for r in selected))
    combined=mean(max(summary[n][k]['pct'] for k in variants) for n in names)
    record=dict(aggregate=aggregate,best_of_three_mean_pct=combined,per_design=summary)
    p.with_suffix('.summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(aggregate,combined)


if __name__=='__main__':
    main()
