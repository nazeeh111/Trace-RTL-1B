"""Check the compact paired labels without importing a learning framework.

This checks recorded care masks and local equality under those masks.
Regenerating the masks, the full circuits and measurements is a separate
operation performed by counter_teacher.py.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
from contrasts import LIMIT,STRUCT,WIDTH,parent
from domain import checked,corpus,sha,raw
from rewrite import Grammar


def analyze(file,partial=False):
    source = gzip.decompress(file.read_bytes())
    data = json.loads(source)
    examples,_ = corpus('fit')
    examples.sort(key=lambda e:(e.index,e.family))
    checked(sha(raw([e.card() for e in examples]))==data['cfg']['parents'],'wrong origins')
    if partial:
        examples = examples[:len(data['records'])]
    groups = defaultdict(Counter)
    ids = set()
    for e,r in zip(examples,data['records'],strict=True):
        checked(e.identity==r['origin'],'incorrect task')
        g = Grammar(e.n,e.out)
        seen = {r['baseline']}
        q = Counter(parents=1,graphs=len(r['labels']),states=len(r['points']))
        checked(len(r['points'])==len({p['step'] for p in r['points']})<=3,'repeated state')
        for key,m in r['labels'].items():
            checked(key not in ids and len(key)==64 and int(key,16)>=0,'duplicate AIG')
            ids.add(key)
            v = m['metrics']
            q.update(failed='area' not in v,late=v.get('slack',1.)<0.)
        for point in r['points']:
            t,c = point['target'],point['care']
            checked(0<=c<=g.m and 0<=t<=g.m and g.norm(t)==t,'care mask')
            if t in g.goals:
                checked(c==g.m,'visible demand relaxed')
            opts = point['options']
            checked(2<=len(opts)<=LIMIT and opts[0]['aig']==r['baseline'],'factual choice')
            minimum = min(a['fee'] for a in opts)
            checked(opts[0]['fee']==minimum and abs(point['scale']-.9-.085*minimum)<1.e-8,'baseline cost')
            q.update(root=t in g.goals,restricted=c!=g.m,observations=len(opts),
                     changes=len(opts)-1,distinct=sum(a['aig']!=r['baseline'] for a in opts))
            outcomes = []
            for a in opts:
                seen.add(a['aig'])
                built = parent(g,t,a['action'])
                checked(not ((built^t)&c),'illegal intervention')
                x = a['features']
                checked(len(x)==WIDTH and all(map(math.isfinite,x)),'features')
                checked(x[a['action'][0]]==1 and x[STRUCT+1]==int(built!=t),'action metadata')
                q.update(changed_truth=built!=t,joint_opportunity=a['joint']>0.,
                         incompatible=x[STRUCT+13]>0.)
                v = r['labels'][a['aig']]['metrics']
                if v.get('cec') and v.get('slack',-1.)>=0.:
                    outcomes.append(v['area'])
            if len(outcomes)==len(opts):
                q.update(valid=1,has_improvement=min(outcomes)<outcomes[0],
                         has_regression=max(outcomes)>outcomes[0],
                         differing=len(set(outcomes))>1,oracle_gain=outcomes[0]-min(outcomes))
        checked(seen==set(r['labels']),'incomplete witness table')
        groups[e.family].update(q)
        groups['all'].update(q)
    if not partial:
        for name in ('parents','states','graphs','observations','changes','distinct','failed','late'):
            checked(groups['all'][name]==data['totals'][name],'total mismatch')
    return dict(ledger=sha(source),groups=groups)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    results = analyze(a.ledger,a.partial)
    if a.out:
        a.out.write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    print(results['ledger'],dict(results['groups']['all']))
