"""Matched-cost comparison with larger classical continuation searches.

A descriptive batch interval preserves dependence within each 16-query
group. The outcome is conditional on a common solver returning a program.
There is no substitution for a solver miss or a timing miss.
"""
from duel import expanded,Path,code as policy,sha,raw,check,freeze,argparse,torch,json,Counter
from scoreboard import paired,np
from trial import sqlite3,read
import gzip


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def outcomes(file):
    scope,info=expanded.load(file,(policy(),))
    check(info['cost']['queries']==384 and scope['settings']['take']==16,'scope')
    bids=[]
    with sqlite3.connect(file.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for i in range(1024,1216,8):
            b=read(db,i)
            bids.extend(len(x['kept']) for x in b['rows'])
    check(len(bids)==len(info['rows']) and sum(bids)==info['cost']['answers'],'budget')
    return scope,bids,info


def compare(a):
    freeze()
    scope,slots,actor=outcomes(a.learned)
    spec=actor['spec']['metadata']['policy']
    check(spec['rank']=='network' and spec['additional']==0,'wrong policy')
    other={}
    summary={}
    for f in a.reference:
        q,s,info=outcomes(f)
        check(q==scope and s==slots and info['spec']['metadata']['policy']['rank']=='cut4' and
              info['spec']['metadata']['policy']['additional']>0,'wrong control')
        ref=info['rows']
        net=actor['rows']
        check(list(ref)==list(net) and all(bool(v['actions'])==bool(net[k]['actions'])
             and v['group']==net[k]['group'] and v['index']==net[k]['index']
             for k,v in ref.items()),'unpaired examples')
        valid=[k for k,v in ref.items() if v['actions']]
        stats=dict(cost=info['cost'],solved=len(valid),missing=len(ref)-len(valid))
        for name in ('first','best'):
            def get(which,field='area'):
                return np.array([which[k]['actions'][name][field] for k in valid])
            groups=[ref[k]['group'] for k in valid]
            prices=paired(get(ref),get(net),groups)
            prices.update(minimum_slack=float(get(net,'slack').min()),
                      total=float(get(net).sum()),base=float(get(ref).sum()))
            stats[name]=prices
        summary[f.stem]=stats
        other[f.stem]=info
        print(f.stem,stats['solved'],info['cost']['search'],actor['cost']['search'],
              stats['first'],stats['best'],flush=True)
    report=dict(engine=code(),settings=scope,slots=slots,learned=actor,controls=other,results=summary)
    a.out.write_bytes(gzip.compress(raw(report),mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','learned'):p.add_argument(k,type=Path)
    p.add_argument('reference',nargs='+',type=Path)
    compare(p.parse_args())

