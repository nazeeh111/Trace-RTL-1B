"""Offline replay requiring only CPython and this checkout.

Recorded implementation metrics can be reaggregated without any tools.
Repeating physical measurements is separate and needs the pinned tools.
"""
from base64 import b64decode
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from domain import Graph, corpus, raw, sha, shannon, checked, evaluate
from rewrite import Grammar
from responses import replay, render
from contrasts import parent
from demonstrate import failure


def candidate(e,x,*,static=False):
    if 'serialized' in x:
        g = Graph.load(b64decode(x['serialized'],validate=True),e.n,len(e.out))
    elif 'order' in x:
        g = shannon(e.n,e.out,x['order'])
    else:
        grammar = Grammar(e.n,e.out)
        plan = replay(grammar,x['trace'],check_every=True)
        g = render(grammar,plan)
        if x.get('switch'):
            failure(grammar,plan,x['switch'],static=static)
        if 'questions' in x:
            questions = x['questions']
            keys = {x['reference']}
            used = 0
            previous = math.inf
            for q in questions:
                checked(q['priority']<=previous,'query ordering')
                previous = q['priority']
                keys.add(q['aig'])
                t = q['target']
                for action in (q['reference'],q['action']):
                    checked(not ((parent(grammar,t,action)^t)&q['care']),'illegal frozen question')
                if q['applied']:
                    checked(tuple(q['action'])==plan[t] and q['value']<x['base_value'],
                            'unverified admission')
                    used += 1
            checked(used==x['events']['changed'] and len(questions)==x['events']['speculations'],
                    'intervention counts')
            checked((x['aig'] not in keys)==bool(x['events']['recombined']),'incorrect recombination')
            if used<2:
                checked(x['aig'] in keys,'unexpected single edit')
    checked(x['aig']==sha(g.binary()) and g.score()==tuple(x['score']),'AIG mismatch')
    checked(evaluate(g)==e.out and x['proof']==1<<e.n,'functional mismatch')


def good(x):
    return bool(x and x.get('cec') and 0.<x.get('area',0)<math.inf and
                0.<=x.get('slack',-1.)<=2.)


def receipt(where):
    data = gzip.decompress((where/'receipts.json.gz').read_bytes())
    summary = json.loads((where/'summary.json').read_bytes())
    sealed = json.loads((where/'lock.json').read_bytes())
    checked(sha(data)==summary['receipts'],'wrong record bytes')
    blob = json.loads(data)
    cfg = blob['cfg']
    checked(cfg==sealed and sha(raw(cfg))==summary['protocol'],'unmatched protocol')
    for name,digest in cfg['models'].items():
        path = where/'models'/name/'price.npz'
        checked(sha(path.read_bytes())==digest,'changed weight file')
    for name,digest in cfg.get('cones',{}).items():
        path = where/'models'/name/'value.npz'
        checked(sha(path.read_bytes())==digest,'changed cone estimator')
    if (where/'recipes.json').is_file():
        checked(cfg['recipes']==json.loads((where/'recipes.json').read_bytes()),'recipe file changed')
    if (where/'training.json').is_file():
        learning = json.loads((where/'training.json').read_bytes())
        models = cfg['models']|cfg.get('cones',{})
        checked(learning['fits'].keys()==models.keys(),'training models changed')
        for name,entry in learning['fits'].items():
            checked(entry['weight']==models[name],'training weight mismatch')
            history = 'training.json' if name in cfg['models'] else 'history.json'
            checked(entry['history']==sha((where/'models'/name/history).read_bytes()),'history changed')
        for name in ('teacher','validation','query-validation','forecast-validation'):
            if name in learning:
                checked(sha((where/(name+'.json')).read_bytes())==learning[name],
                        'changed training diagnostic')
        for name,entry in learning['inputs'].items():
            checked(name in ('labels.json.gz','cones.json.gz','interventions.json.gz'),'unexpected ledger')
            src = (where/name).read_bytes()
            checked(entry['raw']==sha(gzip.decompress(src)) and entry['compressed']==sha(src),
                    'training ledger changed')
    cases,_ = corpus(cfg['fold'])
    checked(sha(raw([e.card() for e in cases]))==cfg['corpus'],'wrong partition')
    rows = [e for e in cases if e.split==cfg['fold']]
    rows.sort(key=lambda e:(e.index,e.family))
    checked(len(rows)==summary['n']==cfg['count'],'missing origins')
    sums = Counter()
    verified,failed = 0,0
    for e,r in zip(rows,blob['rows'],strict=True):
        checked(e.card()==r['card'],'wrong origin')
        g = shannon(e.n,e.out)
        b = sha(g.binary())
        checked(evaluate(g)==e.out and r['source']['aig']==b,'incorrect source')
        m = r['table'][b]
        seen = {b}
        valid = good(m)
        base = m['area'] if valid else 0.
        checked(r['arms'].keys()==cfg['recipes'].keys(),'methods changed')
        for tag,arm in r['arms'].items():
            candidates = arm['proposals']
            checked(len(candidates)==arm['submitted']<=3,'submission count')
            checked(abs(arm['charged']-arm['elapsed']-arm['setup'])<1e-6,'accounting')
            if 'error' in arm or arm['charged']>180.:
                failed += 1
                checked(not candidates,'late proposal')
            values = []
            for x in candidates:
                if 'error' in x:
                    failed += 1
                    values.append(base)
                    continue
                static = cfg['recipes'][tag].get('method',{}).get('observable')=='off'
                candidate(e,x,static=static)
                if 'questions' in x:
                    bound = cfg['recipes'][tag].get('budget',{}).get('queries',4)
                    checked(len(x['questions'])<=bound,'excessive speculative questions')
                verified += 1
                key = x['aig']
                seen.add(key)
                v = r['table'][key]
                values.append(v['area'] if good(v) and valid else base)
            for n in (1,3):
                score = min([base,*values[:n]])
                sums[tag,n,'gain'] += 100.*(1.-score/base) if base else 0.
                sums[tag,n,'area'] += score
                sums[tag,n,'accepted'] += score<base
        checked(seen==set(r['table']),'missing or surplus measurements')
    for tag in cfg['recipes']:
        for n in (1,3):
            ref = summary['panel'][str(n)]['scores'][tag]
            for name in ('gain','area','accepted'):
                val = sums[tag,n,name]
                if name=='gain':
                    val /= len(rows)
                checked(abs(val-ref[name])<1e-5,'aggregate mismatch')
        print(tag,*(round(sums[tag,k,'gain']/len(rows),5) for k in (1,3)),flush=True)
    print('verified',len(rows),'origins',verified,'submissions',failed,'proposal or proof errors')


def training(source):
    from hand import population
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    archive = json.loads(gzip.decompress(source.read_bytes()))
    cones = defaultdict(list)
    extra = source.with_name('cones.json.gz')
    if extra.is_file():
        marks = set()
        for x in json.loads(gzip.decompress(extra.read_bytes()))['entries']:
            checked(x['key'] not in marks,'duplicate isolated wire')
            marks.add(x['key'])
            cones[x['parent'],x['variant']].append(x)
    count = isolated = 0
    for e,witnesses in zip(rows,archive['records'],strict=True):
        outputs = [(-1,sha(shannon(e.n,e.out).binary()))]
        for g,x in population(Grammar(e.n,e.out),archive['headers'][0]['count'],e.key):
            outputs.append((x['variant'],sha(g.binary())))
            for wire in cones.pop((e.identity,x['variant']),[]):
                t = wire['truth']
                single = Grammar(e.n,(t,))
                body,_ = single.emit(dict(x['plan']))
                checked(sha(body.binary())==wire['aig'] and good(wire['metrics']),
                        'isolated observation changed')
                isolated += 1
        for q,(v,s,m) in zip(outputs,witnesses,strict=True):
            checked(q==(v,s),'wrong training program')
            count += int(good(m))
    checked(not cones and count==archive['totals']['labels'],'incomplete training observations')
    print(isolated,'isolated wire prices')
    print('recovered',len(rows),'origins',count,'labels including sources')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--training',action='store_true')
    a = p.parse_args()
    receipt(a.results)
    if a.training:
        if (a.results/'labels.json.gz').is_file():
            training(a.results/'labels.json.gz')
        if (a.results/'interventions.json.gz').is_file():
            from teacher_audit import analyze
            led = analyze(a.results/'interventions.json.gz')
            print('paired labels',led['ledger'],dict(led['groups']['all']))
