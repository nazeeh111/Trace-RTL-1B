"""Population and paired scores retaining every origin and every failure."""
from collections import Counter, defaultdict
from itertools import product
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np
from domain import checked, corpus, raw, sha
from mapping import database, configured, unpack


def valid(metric):
    return bool(metric and metric.get('cec') and 0.<metric.get('area',0)<math.inf
                and 0.<=metric.get('slack',-1.)<=2.)


def observation(r,name,slots):
    arm = r['arms'][name]
    gold = r['table'][r['source']['aig']]
    checked(len(arm['proposals'])==arm['submitted']<=3,'slots')
    ok = valid(gold)
    ref = gold['area'] if ok else 0.
    if 'error' in arm or arm['charged']>180.:
        return dict(gain=0.,signed=0.,best=ref,base=ref,winner=None,valid=0,
                    eligible=int(ok),errors=1,late=0,attempts=0,accepted=None)
    options = arm['proposals'][:slots]
    choices = []
    failed = late = 0
    for j,x in enumerate(options):
        m = r['table'].get(x['aig'])
        if x.get('proof')!=(1<<r['card']['n']) or 'error' in x or not m:
            failed += 1
        elif valid(m):
            choices.append((m['area'],j,m['slack']))
        elif m.get('slack',1.)<0.:
            late += 1
        else:
            failed += 1
    winner = None
    signed = 0.
    area = ref
    accepted = None
    if ok and choices:
        a,i,slack = min(choices)
        signed = 100.*(1.-a/ref)
        if a<ref:
            winner = options[i]['aig']
            area = a
            accepted = i
    return dict(gain=max(0.,signed),signed=signed,best=area,base=ref,winner=winner,
                accepted=accepted,valid=int(bool(choices)),errors=failed,
                eligible=int(ok),late=late,attempts=len(options))


def grouped(rows,tag,k):
    p = [observation(r,tag,k) for r in rows]
    costs = [r['arms'][tag]['elapsed'] for r in rows]
    charges = [r['arms'][tag]['charged'] for r in rows]
    g = [x['gain'] for x in p]
    signed = [x['signed'] for x in p]
    hits = Counter()
    win_slacks = []
    for r,x in zip(rows,p,strict=True):
        if x['winner']:
            win_slacks.append(r['table'][x['winner']]['slack'])
            candidate = r['arms'][tag]['proposals'][x['accepted']]
            hits.update(candidate.get('events',{}))
    sums = {name:sum(x[name] for x in p) for name in
            ('valid','eligible','errors','late','attempts')}
    brief = dict(origins=len(rows),accepted=sum(x>0 for x in g),gain=float(np.mean(g)),
                 signed=float(np.mean(signed)),losses=sum(x<0 for x in signed),
                 area=round(sum(x['best'] for x in p),6),ref=round(sum(x['base'] for x in p),6),
                 proposal_cpu=sum(costs),max_cpu=max(costs),max_charged=max(charges),
                 charged_cpu=sum(charges),mean_charged=float(np.mean(charges)),
                 proposal_wall=sum(r['arms'][tag]['wall'] for r in rows),
                 min_accepted_slack=min(win_slacks,default=None),accepted_commands=dict(hits),**sums)
    return p,brief


def paired(rows,p,q):
    families = defaultdict(list)
    counts = Counter(wins=0,losses=0,ties=0)
    delta = []
    for r,left,right in zip(rows,p,q,strict=True):
        d = left['gain']-right['gain']
        counts.update(wins=d>0,losses=d<0,ties=d==0)
        families[r['card']['family']].append(d)
        delta.append(d)
    names = sorted(families)
    group = np.array([np.mean(families[k]) for k in names])
    gen = np.random.default_rng(291039)
    bootstrap = gen.choice(group,size=(20000,len(names)),replace=True).mean(1)
    interval = np.quantile(bootstrap,[.025,.975])
    signs = np.asarray(list(product((-1.,1.),repeat=len(group))))
    p_sign = float(np.mean(np.abs(signs @ group)>=abs(group.sum())-1.e-10))
    return dict(**counts,paired=float(np.mean(delta)),family_delta=dict(zip(names,group.tolist())),
                family_interval=interval.tolist(),sign_flip=p_sign)


def analyze(cfg,rows):
    panel = {}
    names = list(cfg['recipes'])
    totals = Counter()
    for r in rows:
        for m in r['table'].values():
            totals.update(measured=1,failed='area' not in m,late=m.get('slack',1)<0)
        totals.update(proof_cpu=r['proof_cpu'],mapper_cpu=r['mapper_cpu'],overall_cpu=r['total_cpu'])
    for k in (1,3):
        all_,results = {},{}
        for name in names:
            p,d = grouped(rows,name,k)
            all_[name] = p
            results[name] = d
        pairs = {left:{right:paired(rows,all_[left],all_[right]) for right in names if right!=left}
                 for left in names if left in ('learned','hybrid','write','policy','combination','cone','replicate','direct','aggregate','paired')}
        panel[str(k)] = dict(scores=results,comparisons=pairs)
    return dict(protocol=sha(raw(cfg)),split=cfg['fold'],n=len(rows),totals=dict(totals),panel=panel)


def read(files,partial=False):
    blocks = {}
    cfg = None
    for path in files:
        db = database(path)
        header = configured(db)
        checked(cfg is None or cfg==header['cfg'],'protocol mismatch')
        cfg = header['cfg']
        for i,entry in db.execute('select idx,item from blocks'):
            checked(i not in blocks and i%header['shards']==header['part'],'overlap')
            blocks[i] = unpack(entry)
        db.close()
    checked(bool(blocks),'empty set')
    if not partial:
        checked(set(blocks)==set(range(cfg['count'])),'missing origin')
    return cfg,[blocks[k] for k in sorted(blocks)]


def display(report):
    print(report['split'],report['n'],report['totals'])
    for k,d in report['panel'].items():
        print(k,'slots')
        for name,r in d['scores'].items():
            print(f"{name:15} {r['accepted']:4d}/{r['origins']:<4d} {r['gain']:8.3f}% "
                  f"signed {r['signed']:8.3f}%   {r['area']:8.2f}   "
                  f"CPU {r['proposal_cpu']:8.2f} max {r['max_cpu']:6.2f}   "
                  f"failed {r['errors']} late {r['late']}")
        for name,pairs in d['comparisons'].items():
            for right,x in pairs.items():
                lo,hi = x['family_interval']
                print(f"{name} vs {right:12} {x['wins']:3d}/{x['losses']:3d}/{x['ties']:3d} "
                      f"{x['paired']:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def package(dest,cfg,rows,report):
    dest.mkdir(parents=True,exist_ok=True)
    records = raw(dict(cfg=cfg,rows=rows))
    (dest/'receipts.json.gz').write_bytes(gzip.compress(records,compresslevel=9,mtime=0))
    (dest/'summary.json').write_text(json.dumps(dict(report,receipts=sha(records)),
                                                sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--export',type=Path)
    a = p.parse_args()
    c,rows = read(a.files,a.partial)
    summary = analyze(c,rows)
    display(summary)
    if a.export:
        checked(not a.partial,'partial evidence')
        package(a.export,c,rows,summary)
