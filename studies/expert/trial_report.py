"""Summarize the matched continuation trial without accessing a test panel."""
from pathlib import Path
from collections import Counter
import json
import gzip
import argparse
import math


LABELS=('witness','short','xor','cells')


def check(ok,msg):
    if not ok:raise ValueError(msg)


def load(path):
    return json.loads(path.read_bytes())


def score(books):
    config=None
    ids=None
    results={}
    for name in LABELS:
        prior=Counter();after=Counter();training=Counter();times=Counter()
        members=[]
        for i,book in enumerate(books[name]):
            opts=book['config'].copy()
            check(opts.pop('label')==name and opts['trial'],'unmatched labels')
            if config is None:config=opts
            check(opts==config and book['lo']==i*32 and book['hi']==i*32+32,'different trial')
            check(book['gpu_seconds']==0 and book['cpu']>0 and
                  len(book['experts'])==opts['take'],'incomplete stripe')
            times.update(cpu=book['cpu'],wall=book['wall'])
            for q in book['experts']:
                check(q['before'].get('states',0)==q['after'].get('states',0),'comparison coverage')
                members.append((q['index'],q['rows'],q['before']))
                after.update(q['after']);prior.update(q['before'])
                training.update(raw_states=q['rows'],updates=q['steps'],changed=q['changed'],
                                active=int(q['steps']>0))
                for epoch in q['epochs']:
                    check(q['rows']==epoch['examples'],'incomplete epoch')
                    training.update(epoch)
        if ids is None:ids=members
        check(members==ids and len(set(r[0] for r in members))==len(ids),'different sampled tasks')
        results[name]=dict(after=dict(after),training=dict(training),timing=dict(times),
                         peak_kib=max(q['peak_kib'] for q in books[name]))
        for k in LABELS:check(prior[k]==after[k],'changed denominator')
    return dict(config=config,slots=len(ids),frozen=dict(prior),arms=results,
                timing_scope='Sum of stripe load, train, validation and checkpoint times. Worker initialization excluded.',
                sample='Development decisions of selected experts. Multiple states from the same parent may be correlated.')


def run(root,out):
    raw=out/'stripes.json.gz'
    summary=out/'summary.json'
    if root:
        out.mkdir(exist_ok=True,parents=True)
        sets={}
        for name in LABELS:
            d=root/('sw'+name+'1')
            header=load(d/'lane-0.json')
            check(header['stripes']==list(range(38)),'missing stripes')
            sets[name]=[load(d/f'log-{i:04d}.json') for i in range(38)]
        score(sets)
        raw.write_bytes(gzip.compress(json.dumps(sets,sort_keys=True,allow_nan=False).encode(),mtime=0))
        summary.write_text(json.dumps(score(sets),sort_keys=True,indent=2,allow_nan=False)+'\n')
    measured=score(json.loads(gzip.decompress(raw.read_bytes())))
    check(load(summary)==measured,'stale summary')
    def brief(k,r):
        print(k,r['witness_hit'],r['short_hit'],r['cells_hit'],r['cells_four'],round(r['cells_nll']/r['cells'],5))
    brief('frozen',measured['frozen'])
    for k,v in measured['arms'].items():brief(k,v['after'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'trial')
    a=p.parse_args()
    run(a.runs,a.out)
