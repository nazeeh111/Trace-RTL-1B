"""Separate the effects of the learned ranking and restricted repair rules.

Use a paired two-by-two design at each origin. Positive interactions
indicate a larger learned comparison when global care masks guide repair.
The primary endpoint and its original uncertainty calculation are in
score.py. The extra comparisons here are exploratory.
"""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean
from domain import checked,raw,sha
from sensitivity import gain

TERMS = {
    'learn_dynamic': {'learned':1,'hand':-1},
    'learn_static': {'static':1,'static_hand':-1},
    'repairs_learned': {'learned':1,'static':-1},
    'repairs_hand': {'hand':1,'static_hand':-1},
    'interaction': {'learned':1,'hand':-1,'static':-1,'static_hand':1},
    'repairs_without_extra_walk': {'ordinary':1,'fixed':-1},
    'extra_walk_hand': {'hand':1,'ordinary':-1},
    'extra_walk_static_hand': {'static_hand':1,'fixed':-1},
    'learn_over_joint': {'learned':1,'joint':-1},
}


def report(folder):
    contents = gzip.decompress((folder/'receipts.json.gz').read_bytes())
    summary = json.loads((folder/'summary.json').read_bytes())
    checked(sha(contents)==summary['receipts'],'receipt mismatch')
    data = json.loads(contents)
    recipes = data['cfg']['recipes']
    checked(sha(raw(data['cfg']))==summary['protocol'],'wrong protocol')
    for k,actor in [('static','learned'),('static_hand','hand'),('fixed','ordinary')]:
        q = recipes[actor]
        expected = dict(q,method=dict(q.get('method',{}),rounds=8,observable='off'))
        checked(recipes[k]==expected,'unmatched repair setting')
    panel = {}
    names = {k for q in TERMS.values() for k in q}
    for slots in (1,3):
        outcomes = []
        for r in data['rows']:
            effects = {k:gain(r,r['arms'][k],slots) for k in names}
            outcomes.append((r['card']['family'],effects))
        scores = summary['panel'][str(slots)]['scores']
        for name in names:
            value = fmean(a[name] for _,a in outcomes)
            checked(abs(value-scores[name]['gain'])<1.e-9,'score discrepancy')
        totals = {}
        for name,weights in TERMS.items():
            groups = defaultdict(list)
            delta = []
            for family,y in outcomes:
                x = sum(v*y[q] for q,v in weights.items())
                groups[family].append(x)
                delta.append(x)
            grouped = {k:fmean(rows) for k,rows in groups.items()}
            without = [fmean(v for j,v in grouped.items() if j!=k) for k in grouped]
            totals[name] = dict(points=fmean(delta),families=grouped,
                                wins=sum(v>1.e-9 for v in delta),
                                losses=sum(v< -1.e-9 for v in delta),
                                ties=sum(abs(v)<=1.e-9 for v in delta),
                                leave_one_out=[min(without),max(without)])
        panel[str(slots)] = totals
    return dict(protocol=summary['protocol'],receipts=summary['receipts'],terms=TERMS,panel=panel)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    payload = report(args.folder)
    if args.out:
        args.out.write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')
    for slots,results in payload['panel'].items():
        for name,values in results.items():
            low,high = values['leave_one_out']
            print(slots,name,round(values['points'],4),round(low,4),round(high,4))
