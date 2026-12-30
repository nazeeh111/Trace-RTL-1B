"""Fit context-free and width-only ordered portfolios.

These controls can memorize a strong default for each width, but cannot
respond to a new donor's circuit. They minimize exactly the same mixture
of first and best-three costs used to fit the neural set policy.
"""
from collect_blocks import (
    Path, argparse, json, raw, require, sha, stamp, zlib, code as collection,
)
import numpy as np
from collections import defaultdict
from itertools import combinations
import sqlite3


def code():
    return sha(Path(__file__).read_bytes()+collection().encode())


def best(rows):
    """Use all first tickets and all unordered pairs of companions."""
    values = np.stack(rows)
    opts = sorted((i,j,k) for i in range(18) for j,k in combinations(range(18),2) if i not in (j,k))
    a,b,c = np.asarray(opts).T
    price = values[:,a]
    total = .4*price+.6*np.minimum(price,np.minimum(values[:,b],values[:,c]))
    chosen = int(total.mean(0).argmin())
    ranking = list(opts[chosen])
    ranking.extend(int(i) for i in np.argsort(values.mean(0),kind='stable') if i not in ranking)
    require(len(opts)==2448 and sorted(ranking)==list(range(18)), 'order')
    return dict(parents=len(values),ranking=ranking,objective=float(total[:,chosen].mean()))


def fit(src):
    db = sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('begin')
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['fold']=='train' and cfg['start']==3200 and cfg['end']==3456
            and cfg['engine']==collection() and cfg['technology']==stamp(), 'foreign panel')
    samples = defaultdict(list)
    receipt = []
    for idx,parent,part,blob in db.execute('select idx,parent,fold,item from attempts order by idx'):
        if (idx-3200)%5==0:
            continue
        v = json.loads(zlib.decompress(blob))
        require(part=='train' and 3200<=idx<3456 and v['parent']==parent and
                v['seal']==sha(raw(v['cells'])), 'wrong parent')
        area = np.zeros(18)
        valid = np.zeros(18,dtype=bool)
        for cell in v['cells']:
            slot = 2*cell['encoding']+cell['ordinal']
            for j,tag in enumerate(('line','root','offset')):
                m = v['metrics'][cell['plans'][tag]['graph']]
                area[3*slot+j] = m.get('area',0.)
                valid[3*slot+j] = m.get('slack',-1.)>=0.
        positive = np.sort(area[area>0.])
        cost = area/positive[(len(positive)-1)//2]
        cost[~valid] = cost.max()+.25
        for group in ('all',str(v['width'])):
            samples[group].append(cost)
        receipt.append([idx,parent,v['seal'],cost.tolist()])
    db.close()
    require(len(receipt)==204 and len({v[1] for v in receipt})==204, 'size')
    return dict(engine=code(),config=cfg,seal=sha(raw(receipt)),
                tables={k:best(v) for k,v in samples.items()})


def select(tables,encodings,width=None):
    order = tables.get(str(width),tables['all'])['ranking']
    indices = {}
    for i,enc in enumerate(encodings):
        ordinal = encodings[:i].count(enc)
        for j in range(3):
            indices[3*(2*enc+ordinal)+j] = 3*i+j
    result = [indices[h] for h in order if h in indices][:3]
    require(len(set(result))==3,'insufficient slots')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    result = fit(a.data)
    a.out.write_bytes(raw(result)+b'\n')
    print('empirical orders',[(k,v['ranking'][:3],v['parents']) for k,v in result['tables'].items()])
