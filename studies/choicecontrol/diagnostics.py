"""Inspect the constructive effect of local substitutions after scoring.

A wire is compared as its truth table at the final implementation's
internal AND node. Exclude both phases of inputs, outputs and constants.
A new table can be a consequence of upstream choices too. Its novelty
is relative to the named finite controls only.
"""
from argparse import ArgumentParser
from collections import Counter
from base64 import b64decode
import gzip
import json
from pathlib import Path
from domain import Graph, checked, corpus, sha, shannon
from hidden import hidden
from responses import replay, render
from rewrite import Grammar


def reconstruct(e,x):
    if 'serialized' in x:
        return Graph.load(b64decode(x['serialized'],validate=True),e.n,len(e.out))
    if 'order' in x:
        return shannon(e.n,e.out,x['order'])
    g = Grammar(e.n,e.out)
    return render(g,replay(g,x['trace']))


def eligible(m):
    return m.get('cec') and m.get('area',0.)>0. and 0.<=m.get('slack',-1.)<=2.


def report(folder,targets,controls):
    summary = json.loads((folder/'summary.json').read_bytes())
    data = gzip.decompress((folder/'receipts.json.gz').read_bytes())
    checked(sha(data)==summary['receipts'],'digest mismatch')
    payload = json.loads(data)
    cfg = payload['cfg']
    rows,_ = corpus(cfg['fold'])
    examples = [e for e in rows if e.split==cfg['fold']]
    examples.sort(key=lambda e:(e.index,e.family))
    checked(set(controls+targets)<=cfg['recipes'].keys(),'unknown method')
    checked(not set(controls)&set(targets),'self comparison')
    def independent(name):
        return not {'model','cone','estimate'}&cfg['recipes'][name].keys()
    checked(all(map(independent,controls)),'learned control')
    totals = {k:Counter() for k in targets}
    by_budget = {k:{str(q):Counter() for q in (1,3)} for k in targets}
    cases = {k:[] for k in targets}
    for e,r in zip(examples,payload['rows'],strict=True):
        checked(e.card()==r['card'],'origin mismatch')
        baseline = r['table'][r['source']['aig']]
        ref = baseline['area'] if eligible(baseline) else 0.
        available = hidden(shannon(e.n,e.out))
        fixed = {r['source']['aig']}
        best = ref
        for name in controls:
            arm = r['arms'][name]
            union = arm['search'].get('available')
            if union is not None:
                available.update(union)
            for x in arm['proposals']:
                if 'error' in x:
                    continue
                fixed.add(x['aig'])
                internals = hidden(reconstruct(e,x))
                if union is not None:
                    checked(internals<=set(union),'incomplete fixed coverage')
                available.update(internals)
                m = r['table'][x['aig']]
                if eligible(m):
                    best = min(best,m['area'])
        for name in targets:
            arm = r['arms'][name]
            stats = totals[name]
            count = arm['search'].get('counts',{})
            stats.update(search_menus=count.get('menus',0),search_changed=count.get('changed',0),
                         scored=count.get('scored',0),search_rewritten=count.get('rewritten',0),
                         speculative=count.get('speculations',0),jointly_built=count.get('recombined',0),
                         search_links=count.get('links',0),origins=1)
            proposals = []
            for j,x in enumerate(arm['proposals']):
                if 'error' in x:
                    continue
                graph = reconstruct(e,x)
                checked(sha(graph.binary())==x['aig'],'AIG mismatch')
                fresh = hidden(graph)-available
                swap = x.get('switch')
                stats.update(submitted=1,novel_aig=x['aig'] not in fixed,novel_hidden=bool(fresh),
                             with_switch=bool(swap),with_flexible_switch=bool(swap and swap['different']))
                m = r['table'][x['aig']]
                if not eligible(m):
                    continue
                proposals.append((m['area'],j+1,x,fresh))
            for slots in (1,3):
                passing = [p for p in proposals if p[1]<=slots and p[0]<ref]
                if not passing:
                    continue
                area,rank,x,extra = min(passing)
                agg = by_budget[name][str(slots)]
                events = x['events']
                changed_hidden = bool(x.get('switch') and x['switch']['different'])
                agg.update(accepted=1,novel_aig=x['aig'] not in fixed,novel_hidden=bool(extra),
                           local_changes=events['changed'],menus=events['menus'],
                           changed_hidden=changed_hidden,
                           restricted_repairs=events.get('rewritten',0),
                           jointly_built=events.get('recombined',0),
                           links=events.get('links',0),borrowed=events.get('borrowed',0),
                           beat_fixed_union=area<best,
                           novel_and_better=bool(extra) and area<best)
                if slots==3 and area<best and extra and changed_hidden:
                    cases[name].append(dict(origin=e.name,slot=rank,source=ref,fixed=best,
                                            candidate=area,new_wires=len(extra)))
    return dict(protocol=summary['protocol'],controls=controls,panel=by_budget,all=totals,
                cases=cases)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--targets',nargs='+',default=['learned','replicate'])
    p.add_argument('--controls',nargs='+',default=['fixed','orders','catalog','hand','wide'])
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    text = json.dumps(report(a.results,a.targets,a.controls),indent=2,sort_keys=True)+'\n'
    if a.out:
        a.out.write_text(text)
    else:
        print(text,end='')
