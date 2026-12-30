"""Post-hoc marginal effects of the guide and selector on the crossed subset.

Average over the other role before taking a paired difference. Count which
selected results first appeared after the seed population. Compare the same
24 specifications with the initial, non-evolving 60-slot constructor.
"""
from comparison import (Path,argparse,json,raw,require,sha,paired,benefits,np,best)
import gzip


def update(row,which):
    row=dict(row,reference=which)
    return benefits(row)[0]


def build(primary,second):
    labels=second['config']['arms']
    rows=second['records']
    values=[benefits(r)[0] for r in rows]
    lookup={v['i']:v for v in primary['records']}
    common=[]
    origins={}
    for r in rows:
        v=lookup[r['i']]
        ref=r['reference']
        require(v['parent']==r['parent'] and ref==v['reference'] and
               v['metrics'][ref]==r['metrics'][ref],'different reference')
        common.append(update(v,ref))
    changes={}
    arms={}
    for label in labels:
        key=label+'/'+label
        slots=[]
        edits=[]
        for r in rows:
            h=best(r['metrics'],r['nominated'][key])
            if h is None:continue
            history=r['panels'][label]['history']
            slot=next(j for j,p in enumerate(history) if p[1]==h)
            plan=history[slot][0]
            slots.append(slot)
            if slot>=20:edits.append(plan)
        origins[key]=dict(slots=slots,seeds=len(slots)-len(edits),generated=len(edits),
            with_control_phase=sum(bool(p.get('flips')) for p in edits))
        for role in ('generator','selector'):
            names=[label+'/'+k if role=='generator' else k+'/'+label for k in labels]
            arms[role,label]=np.array([np.mean([v[name] for name in names]) for v in values])
        score=np.asarray([v[key] for v in values])
        fixed=label+'_adapt'
        matching=np.asarray([v[fixed] for v in common])
        changes[key]=dict(primary_method=fixed,primary=float(matching.mean()),crossed=float(score.mean()),
                       crossed_minus_primary=paired(score,matching))
    effects={}
    for role in ('generator','selector'):
        effects[role]={}
        for label in labels:
            a=arms[role,label]
            effects[role][label]=dict(mean=float(a.mean()),joint_minus_this=paired(arms[role,'joint'],a))
    return dict(cases=len(rows),comparison=changes,origin=origins,marginals=effects)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('primary','crossed','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    primary=json.loads(gzip.decompress(a.primary.read_bytes()))
    second=json.loads(gzip.decompress(a.crossed.read_bytes()))
    result=build(primary,second)
    result.update(primary=sha(a.primary.read_bytes()),crossed=sha(a.crossed.read_bytes()))
    a.out.write_bytes(raw(result)+b'\n')
    print(json.dumps(result,indent=2),flush=True)

