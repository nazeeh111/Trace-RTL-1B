"""Paired donor-level results from sealed three-proposal experiments.

The first circuit is fixed before measurement. The best of three is an
oracle over the same three submissions, after verification. Positive gain
allows abstention when no submitted implementation improves on a feasible
reference. Every donor remains in the denominator. Signed gain separately
shows losses when both sides meet timing.

The paired bootstrap resamples whole donors within the observed cohort.
These intervals are descriptive, not corrected for multiple comparisons.
"""
import argparse
import gzip
import hashlib
import json
import math
import sqlite3
import zlib
from pathlib import Path
from collections import Counter
from statistics import mean
import numpy as np


def raw(v):
    return json.dumps(v, sort_keys=True, separators=(',',':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path, partial=False):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    db.execute('begin')
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['fold']=='train' and cfg['cap']==3 and cfg['proposal_seconds']==180,
            'incorrect experiment')
    rows = []
    for parent,part,idx,blob in db.execute('select * from attempts order by idx'):
        v = json.loads(zlib.decompress(blob))
        plan = v['plan']
        signature = plan['seal']
        receipt = json.loads(zlib.decompress(
            db.execute('select item from plans where idx=?',(idx,)).fetchone()[0]))
        require(receipt==plan and sha(raw(plan['offers']))==signature, 'unsealed choices')
        require(part=='train' and parent==plan['parent'] and idx==v['index']
                and cfg['start']<=idx<cfg['end'], 'changed parent')
        require(plan['cpu']+v['setup']<cfg['proposal_seconds'] and v['symbolic']>0,
                'proposal budget or graph check')
        addresses = set()
        for choices in plan['offers'].values():
            ids = {x['graph'] for x in choices}
            require(1<=len(choices)<=cfg['cap'] and len(ids)==len(choices), 'ticket count')
            addresses.update(ids)
        require(set(v['metrics'])==addresses, 'incomplete mapping')
        rtl = cfg['rtl_every'] and (idx-cfg['start'])%cfg['rtl_every']==0
        require(set(v['rtl'])==(addresses if rtl else set()), 'changed RTL subset')
        for m in v['rtl'].values():
            require('area' not in m or m.get('cec') is True, 'unverified RTL')
        for m in [*v['metrics'].values(), *v['rtl'].values()]:
            require('error' in m or 0<m['area']<100000 and -100<m['slack']<2, 'invalid metric')
        rows.append(v)
    db.close()
    if not partial:
        require([r['index'] for r in rows]==list(range(cfg['start'],cfg['end'])),
                'unfinished cohort')
    return cfg,rows


def tickets(v, name):
    p = v['plan']
    if name=='ripple':
        return [p['anchor']]
    return [r['graph'] for r in p['offers'][name]]


def best(v, kind, name, count, adp=False):
    labels = [v[kind][h] for h in tickets(v,name)[:count]]
    costs = [m['area']*(2.-m['slack'] if adp else 1.) for m in labels
             if 'area' in m and (adp or m['slack']>=0.)]
    return min(costs,default=math.inf)


def paired(x,y):
    valid = np.isfinite(x)&np.isfinite(y)
    p = np.zeros(len(x),np.float64)
    p[valid] = 100.*(1.-x[valid]/y[valid])
    return p


def interval(x,boot):
    means = x[boot].mean(1)
    lo,hi = np.quantile(means,[.025,.975])
    return [round(float(s),6) for s in (np.mean(x),lo,hi)]


def contest(rows, kind, names, reference, target, k, boot):
    areas = {name:np.asarray([best(x,kind,name,k) for x in rows]) for name in names}
    delays = {name:np.asarray([best(x,kind,name,k,True) for x in rows]) for name in names}
    y = areas[reference]
    signed = {name:paired(x,y) for name,x in areas.items()}
    gains = {name:x.clip(min=0.) for name,x in signed.items()}
    table = {}
    for name,x in areas.items():
        common = np.isfinite(x)&np.isfinite(y)
        d = paired(delays[name],delays[reference])
        detail = dict(
            on_time=int(np.isfinite(x).sum()),
            recoveries=int((np.isfinite(x)&~np.isfinite(y)).sum()),
            new_misses=int((~np.isfinite(x)&np.isfinite(y)).sum()),
            common=int(common.sum()), wins=int((common&(x<y)).sum()),
            ties=int((common&(x==y)).sum()), losses=int((common&(x>y)).sum()),
            gain_pct=interval(gains[name],boot), signed_pct=interval(signed[name],boot),
            adp_signed_pct=interval(d,boot),
            target_minus_arm_gain_pp=interval(gains[target]-gains[name],boot),
            target_minus_arm_signed_pp=interval(signed[target]-signed[name],boot),
            same_submission=int(sum(tickets(v,name)[:k]==tickets(v,target)[:k] for v in rows)))
        table[name]=detail
    return dict(n=len(rows), reference=reference, target=target, k=k, arms=table)


def substrate(rows,kind,target,references):
    names = list(rows[0]['plan']['offers'])+['ripple']
    require(all(set(x['plan']['offers'])==set(names[:-1]) for x in rows), 'changed arms')
    rng = np.random.default_rng(690113)
    boot = rng.integers(0,len(rows),(4096,len(rows)),dtype=np.int32)
    metrics = [m for r in rows for m in r[kind].values()]
    summary = dict(n=len(rows),graphs=len(metrics),failed=sum('area' not in m for m in metrics),
                   late=sum(m.get('slack',0)<0 for m in metrics),
                   widths=dict(Counter(x['plan']['width'] for x in rows)))
    for ref in references:
        summary[ref] = {str(k):contest(rows,kind,names,ref,target,k,boot) for k in (1,3)}
    return summary


def overhead(rows):
    setup = [v['setup'] for v in rows]
    totals = [v['plan']['cpu']+v['setup'] for v in rows]
    result = dict(
        max_startup_cpu=max(setup), max_proposal_cpu_with_startup=max(totals),
        peak_process_kib=max(v['peak'] for v in rows),
        peak_bdd_nodes=max(v['symbolic'] for v in rows),
        sum_proposal_cpu=sum(v['plan']['cpu'] for v in rows),
        sum_proof_cpu=sum(v['proof'] for v in rows),
        sum_abc_cpu=sum(v['map_cpu'] for v in rows),
        sum_rtl_cpu=sum(v['rtl_cpu'] for v in rows),
        sum_verification_cpu=sum(v['verify_cpu'] for v in rows))
    methods = {}
    for name in rows[0]['plan']['costs']:
        charges = [v['plan']['costs'][name]+v['plan']['shared'] for v in rows]
        proof = Counter()
        for v in rows:
            diag = v['plan']['diagnostics'][name]
            if 'trials' in diag:
                proof.update(diag)
        methods[name] = dict(max_cpu=max(charges), mean_cpu=mean(charges), rounding=dict(proof))
    result['arms'] = methods
    return result


def compact(v):
    plan = v['plan']
    result = dict(index=v['index'], nodes=v['symbolic'],
        **{k:plan[k] for k in ('parent','seal','width','anchor','offers')})
    result['encoding'] = plan['encoding']
    if 'body' in plan:
        result['body'] = plan['body']
    if 'cells' in plan:
        result['cells'] = plan['cells']
        result['shortlist'] = plan['diagnostics']['portfolio_set']
        result['switches'] = {name:v for name,v in plan['diagnostics'].items() if 'shift' in v}
    for name in ('metrics','rtl'):
        result[name] = {h:{k:w for k,w in m.items() if not k.endswith('cpu')}
                        for h,m in v[name].items()}
    return result


def report(cfg, rows, target='actor', references=('standard','dynamic','ripple')):
    data = dict(settings=cfg, n=len(rows), receipts=sha(raw([x['plan']['seal'] for x in rows])),
                resources=overhead(rows))
    for kind in ('metrics','rtl'):
        subset = [r for r in rows if r[kind]]
        if not subset:
            continue
        stats = substrate(subset,kind,target,references)
        data[kind] = stats
        print(kind,len(subset),stats['graphs'],'failures',stats['failed'],'late',stats['late'])
        for tag in references[:1]:
            for k,result in stats[tag].items():
                print('cap',k,'versus',tag)
                for name,s in result['arms'].items():
                    print(name,s['on_time'],s['wins'],s['ties'],s['losses'],
                          round(s['gain_pct'][0],3),round(s['signed_pct'][0],3),
                          round(s['target_minus_arm_gain_pp'][0],3))
    return data


def save(out,cfg,rows,summary):
    out.mkdir(parents=True,exist_ok=True)
    audit = gzip.compress(raw(dict(config=cfg,records=list(map(compact,rows))))+b'\n',mtime=0)
    (out/'receipts.json.gz').write_bytes(audit)
    summary.update(audit_sha256=sha(audit))
    (out/'results.json').write_bytes(raw(summary)+b'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--partial',action='store_true')
    a = p.parse_args()
    require(not (a.partial and a.out), 'partial reports are console only')
    cfg,rows = load(a.trial,a.partial)
    if rows:
        result = report(cfg,rows)
        if a.out:
            save(a.out,cfg,rows,result)
