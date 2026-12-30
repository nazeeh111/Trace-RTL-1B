"""Compact training diagnostics and check overlap between mapping passes."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import hashlib
import json
import sqlite3
import zlib


def require(ok,note):
    if not ok:
        raise ValueError(note)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readrows(path):
    d = sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    d.execute('begin')
    cfg = json.loads(d.execute('select config from header').fetchone()[0])
    require(cfg['start']==3200 and cfg['end']==3456 and cfg.get('part',cfg.get('fold'))=='train',
            'training cohort')
    try:
        for i,idx,parent,part,blob in d.execute(
                'select idx-3200, idx,parent,fold,item from attempts order by idx'):
            row = json.loads(zlib.decompress(blob))
            require(0<=i<256 and part=='train' and parent==row['parent'],'wrong row')
            yield idx,row
    finally:
        d.close()


def account(rows, before, first, second, after):
    z = Counter(parents=1)
    a,b,c,d = [rows[t] for t in (before,first,second,after)]
    if not all('area' in r for r in (a,b,c,d)):
        return z
    x,y,u,v = [r['area'] for r in (a,b,c,d)]
    valid = min(r['slack'] for r in (a,b,c,d))>=0
    strict = v<x<min(y,u)
    z.update(measured=1,all_meet=int(valid),both_partials_costlier=int(valid and x<min(y,u)),
             strict=int(strict),verified_strict=int(valid and strict),
             robust=int(valid and v<.99*x and min(y,u)>1.01*x),
             interaction_sum_pct=100.*(y+u-x-v)/x)
    if min(a['slack'],d['slack'])>=0:
        z.update(endpoints=1,net_pct=100.*(1.-v/x),saved_pct=100.*max(0.,1.-v/x))
    return z


def observations(folder,partial=False):
    inputs = {}
    summary = defaultdict(Counter)
    for idx,row in readrows(folder/'cohort.sqlite'):
        inputs[idx] = row
        m = row['metrics']
        summary['original'].update(parents=1,graphs=len(m),rtl=len(row['rtl']),
             interventions=len(row['outputs']),failed=sum('area' not in r for r in m.values()))
        labels = {k:m[t['graph']] for k,t in row['outputs'].items()}
        summary['edits'].update(account(labels,'line','a','b','ab'))
    require(len(inputs)==256,'incomplete first panel')
    for idx,row in readrows(folder/'blocks.sqlite'):
        before = inputs[idx]
        require(row['parent']==before['parent'],'mismatched parent')
        m = row['metrics']
        z = summary['blocks']
        z.update(parents=1,graphs=len(m),cells=len(row['cells']),
                 failed=sum('area' not in v for v in m.values()))
        overlap = m.keys()&before['metrics'].keys()
        require(before['anchor']['anchor'] in overlap,'different nominal cell')
        for h in overlap:
            old = before['metrics'][h]
            drift = any(old.get(k)!=m[h].get(k) for k in ('area','slack'))
            z.update(repeated=1,metric_changes=int(drift))
        active = next(c for c in row['cells'] if 'both' in c['plans'])
        require(active['encoding']==before['anchor']['encoding'],'different assignment')
        labels = {k:m[t['graph']] for k,t in active['plans'].items()}
        event = account(labels,'root','left','right','both')
        summary['shifts'].update(event)
        summary['shift_encoding_'+str(active['encoding'])].update(event)
        live = [v['area'] for v in m.values() if v.get('slack',-1)>=0]
        refs = [labels[k]['area'] for k in ('line','root','brent') if labels[k].get('slack',-1)>=0]
        if refs and live:
            z.update(comparable=1,available=int(min(live)<min(refs)),
                     oracle_over_standard_pct=100.*(1.-min(live)/min(refs)))
    if not partial:
        require(summary['blocks']['parents']==256,'incomplete block panel')
    return {k:dict(v) for k,v in summary.items()}


def metrics(folder):
    result = {}
    for name in ('joint','absolute','separate','shuffle','actor',
                 'block-joint','block-trace','block-separate','block-shuffle',
                 'portfolio-set','portfolio-individual','portfolio-unary','portfolio-shuffle'):
        source = folder/name
        v = json.loads((source/'metrics.json').read_bytes())
        cfg = v['config']
        require(cfg['panel']['parents']==256 and len(v['history'])==cfg['epochs'],
                'partial training')
        entry = dict(config=cfg,signed_sha256=digest(source/'int8.safetensors'),
                     signed_bytes=(source/'int8.safetensors').stat().st_size)
        if name.startswith(('block-','portfolio-')):
            entry.update(metrics=v['metrics'],cpu=v['fit_cpu'],epoch=v['selected'][1])
        elif name=='actor':
            cpu = sum(x['train']['cpu']+x['valid']['cpu'] for x in v['history'])
            entry.update(metrics=v['test'],cpu=cpu,epoch=v['best'][1])
        else:
            entry.update(metrics={k:v[k] for k in ('selected','signed','analytic')},
                         cpu=v['training_cpu'],epoch=v['best'][1])
        result[name] = entry
    return result


def pretraining(folder):
    source = folder.parent/'actor66'
    v = json.loads((source/'metrics.json').read_bytes())
    require(v['config']['panel'] is None and len(v['history'])==24,'pretraining mismatched')
    return dict(config=v['config'],epoch=v['best'][1],metrics=v['test'],
                initial_sha256=digest(source/'initial.safetensors'),
                selected_sha256=digest(source/'best.safetensors'),
                cpu=sum(x['train']['cpu']+x['valid']['cpu'] for x in v['history']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--partial',action='store_true')
    a = p.parse_args()
    require(not (a.partial and a.out),'do not publish incomplete data')
    counts = observations(a.folder,a.partial)
    for k,v in counts.items():
        print(k,v,flush=True)
    if a.out:
        a.out.mkdir(parents=True,exist_ok=True)
        summary = dict(observations=counts,runs=metrics(a.folder),pretraining=pretraining(a.folder))
        (a.out/'training.json').write_text(json.dumps(summary,sort_keys=True,
                                            separators=(',',':'),allow_nan=False)+'\n')
