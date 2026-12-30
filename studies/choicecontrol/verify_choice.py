"""Replay recovered programs and optionally repeat policy inference and mapping."""
from pathlib import Path
from base64 import b64decode
import argparse
import gzip
import json
from domain import Graph,checked, corpus, raw, sha, shannon
from mapping import measured
from rewrite import Grammar
from responses import replay, render
from baselines import classic
from score import analyze
from trial import inputs, offer, verify_graph


def rebuild(e,r,cache):
    if 'trace' in r:
        grammar = Grammar(e.n,e.out)
        program = replay(grammar,r['trace'],check_every=True)
        return render(grammar,program)
    if 'order' in r:
        return shannon(e.n,e.out,r['order'])
    if 'serialized' in r:
        return Graph.load(b64decode(r['serialized'],validate=True),e.n,len(e.out))
    if not cache:
        offered,_ = classic(e.n,e.out)
        cache.update((entry['aig'],g) for g,entry in offered)
    return cache[r['aig']]


def audit_case(r,e,recipes,models,infer=False,remap=False):
    checked(e.card()==r['card'],'different origin')
    gold = shannon(e.n,e.out)
    source = verify_graph(e.out,gold)
    checked(source['aig']==r['source']['aig'],'reference change')
    graphs = {source['aig']:gold}
    checked(set(r['arms'])==set(recipes),'lost arm')
    cache = {}
    for name,q in recipes.items():
        arm = r['arms'][name]
        offered = arm['proposals']
        checked(len(offered)==arm['submitted']<=3,'slot accounting')
        checked(len({x['aig'] for x in offered})==len(offered),'duplicate proposal')
        if 'error' in arm or arm['charged']>180.:
            checked(not offered,'failed program retained')
            continue
        if infer:
            current,info = offer(e,q,models.get(q.get('model')),models.get(q.get('estimate',q.get('cone'))))
            checked(info.get('available')==arm['search'].get('available'),'fixed wire set changed')
            for (g,a),b in zip(current,offered,strict=True):
                checked(a['aig']==b['aig'],'decision changed')
                if 'trace' in a:
                    checked(raw(a['trace'])==raw(b['trace']),'commands changed')
                    for field in ('switch','questions','events'):
                        checked(raw(a.get(field))==raw(b.get(field)),'intermediate decision changed')
        for x in offered:
            if 'error' in x:
                continue
            h = rebuild(e,x,cache)
            verified = verify_graph(e.out,h)
            checked(verified['aig']==x['aig'] and verified['rows']==x['proof'],'bad replay')
            graphs[x['aig']] = h
    keys = sorted(graphs)
    checked(set(keys)==set(r['table']),'measurement set')
    if remap:
        for lo in range(0,len(keys),40):
            group = keys[lo:lo+40]
            repeated = measured([graphs[h] for h in group])
            for h,q in zip(group,repeated,strict=True):
                checked(raw(q)==raw(r['table'][h]),'mapping changed')
    return len(graphs)


def run(a):
    report = json.loads((a.results/'summary.json').read_bytes())
    payload = gzip.decompress((a.results/'receipts.json.gz').read_bytes())
    checked(sha(payload)==report.pop('receipts'),'altered receipts')
    receipt = json.loads(payload)
    cfg = receipt['cfg']
    examples,methods,models,source = inputs(a.recipes,a.models,cfg['fold'])
    if a.map:
        checked(raw(source)==raw(cfg),'mapper environment changed')
    else:
        checked(raw({k:v for k,v in source.items() if k!='technology'})==
                raw({k:v for k,v in cfg.items() if k!='technology'}),'implementation changed')
    checked(raw(analyze(cfg,receipt['rows']))==raw(report),'summary changed')
    n = 0
    checked_families = set()
    repeated = {}
    for i,(r,e) in enumerate(zip(receipt['rows'],examples,strict=True)):
        include = not a.first_per_family or e.family not in checked_families
        count = audit_case(r,e,methods,models,a.infer and include,a.map and include)
        n += count
        checked_families.add(e.family)
        if include and (a.map or a.infer):
            repeated[e.name] = count
        if i%12==11:
            print(i+1,n,flush=True)
    record = dict(protocol=sha(raw(cfg)),receipts=sha(payload),origins=len(examples),networks=n,
                  repeated=repeated,mapper=a.map,policy=a.infer,first_per_family=a.first_per_family)
    if a.report:
        a.report.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    print('verified',len(examples),n,len(repeated),sum(repeated.values()),sha(payload),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('recipes',type=Path)
    p.add_argument('models',type=Path)
    p.add_argument('--infer',action='store_true')
    p.add_argument('--map',action='store_true')
    p.add_argument('--first-per-family',action='store_true',
                   help='repeat inference and mapping on the first origin per family')
    p.add_argument('--report',type=Path)
    run(p.parse_args())
