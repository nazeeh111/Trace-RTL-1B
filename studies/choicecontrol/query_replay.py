"""Replay one held-out query per fitting parent from compact decision codes.

Two generator families are withheld in each of five refits. Each code is
the local state index times two plus the zero-based index of a rival. The
summary also records the digest of every held-out numerical prediction.
Use --folds to reconstruct these codes from the fit_opportunity checkpoints.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import fmean
from domain import PARTS,checked,corpus,raw,sha


def choices(data,records,examples,where):
    folds = [PARTS['fit'].index(e.family)%5 for e in examples]
    groups = {}
    fingerprints = {}
    for kind in data['cpu']:
        by_fold = []
        hashes = []
        for k in range(5):
            tag = [data['source'],data['program'],data['epochs'],data['seed'],kind,k]
            name = sha(raw(tag))+'.json'
            values = json.loads((where/name).read_bytes())['values']
            hashes.append(sha(raw(values)))
            by_fold.append(iter(values))
        codes = []
        risk = 1. if 'gated' in kind else .25
        for i,record in zip(folds,records,strict=True):
            ranked = []
            for state,p in enumerate(record['points']):
                outputs = next(by_fold[i])
                for j,option in enumerate(p['options'][1:]):
                    plus,minus = outputs[j]
                    rank = p['scale']*(plus-risk*minus)
                    ranked.append((rank,2*state+j))
            codes.append(max(ranked,key=lambda q:q[0])[1])
        checked(all(next(q,None) is None for q in by_fold),'unused predictions')
        groups[kind] = bytes(codes).hex()
        fingerprints[kind] = hashes
    return dict(decisions=groups,fold_hashes=fingerprints)


def audit(where,folds):
    ledger = gzip.decompress((where/'interventions.json.gz').read_bytes())
    data = json.loads((where/'query-validation.json').read_bytes())
    checked(sha(ledger)==data['source'],'validation from another dataset')
    records = json.loads(ledger)['records']
    examples,_ = corpus('fit')
    examples.sort(key=lambda e:(e.index,e.family))
    destination = where/'query-decisions.json'
    if folds:
        evidence = choices(data,records,examples,folds)
    else:
        frozen = json.loads(destination.read_bytes())
        evidence = {k:frozen[k] for k in ('decisions','fold_hashes')}
    codes = {k:bytes.fromhex(x) for k,x in evidence['decisions'].items()}
    checked(codes.keys()==data['cpu'].keys() and
            all(len(q)==len(records) for q in codes.values()),'decision coverage')
    families = defaultdict(lambda:defaultdict(list))
    panels = defaultdict(list)
    for index,(record,e) in enumerate(zip(records,examples,strict=True)):
        checked(record['origin']==e.identity,'example order')
        base = record['labels'][record['baseline']]
        area = base['metrics']['area']
        gate = base['score'][0]
        actions = {}
        for i,point in enumerate(record['points']):
            opts = point['options']
            for j,option in enumerate(opts[1:]):
                item = record['labels'][option['aig']]
                metric = item['metrics']
                checked(metric['cec'] and metric['slack']>=0.,'invalid diagnostic label')
                change = area-metric['area']
                fee = opts[0]['fee']-option['fee']
                accepted = item['score'][0]<gate
                value = change if accepted else 0.
                actions[2*i+j] = dict(hand=fee,impact=point['scale']+.1*fee,
                                     joint=fee+.8*(option['joint']-opts[0]['joint']),
                                     oracle=change,node=accepted,metric=value)
        selected = {k:q[index] for k,q in codes.items()}
        for kind in ('hand','impact','joint','oracle'):
            selected[kind] = max(actions,key=lambda i:actions[i][kind])
        for k,key in selected.items():
            action = actions[key]
            panels[k].append((key,action))
            families[k][e.family].append(action['metric'])
    stats = {}
    for kind,items in panels.items():
        counts = Counter()
        for code,x in items:
            counts.update(admitted=x['node'],wins=x['metric']>0,losses=x['metric']<0)
        group = {f:fmean(points) for f,points in families[kind].items()}
        value = fmean(x['metric'] for _,x in items)
        direct = fmean(x['oracle'] for _,x in items)
        expected = data['groups']['1'][kind]
        checked(isclose(value,expected['nodes_choice'],abs_tol=1.e-10)
                and isclose(direct,expected['sum_changes'],abs_tol=1.e-10),
                'query diagnostic mismatch')
        stats[kind] = dict(parents=len(items),**counts,family=group,
                           admitted_mean=value,direct_mean=direct)
    pairs = {}
    for rival in ('hand','impact','blind','shuffle','proxy','gated','blind-gated'):
        counts = Counter()
        for (a,x),(b,y) in zip(panels['measured'],panels[rival],strict=True):
            diff = x['metric']-y['metric']
            counts.update(same=a==b,wins=diff>0,losses=diff<0,ties=diff==0)
        d = {f:v-stats[rival]['family'][f] for f,v in stats['measured']['family'].items()}
        pairs[rival] = dict(**counts,mean=fmean(d.values()),by_family=d)
    payload = dict(**evidence,source=data['source'],summary=stats,measured_minus=pairs)
    if folds:
        print(json.dumps(payload,sort_keys=True,indent=2))
    else:
        checked(raw(payload)==raw(frozen),'validation receipt changed')
        for k,q in sorted(stats.items()):
            print(k,q['admitted'],q['wins'],q['losses'],round(q['admitted_mean'],6))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--folds',type=Path)
    a = p.parse_args()
    audit(a.results,a.folds)
