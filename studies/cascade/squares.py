"""Paired difference in differences with both valid edit orders.

A strict rise requires that each singleton is worse than the start and
the joint program is better. An interaction can be real even when an
increase is avoidable. The post-routing subset is fixed by roster index.
"""
from routes import (load,config,db_open,specification,validate,require,code as route_code,
                    environment,approved,Path,raw,sha,zlib,json,Counter,argparse,math)
import statistics
import itertools


def code():return sha(Path(__file__).read_bytes()+route_code().encode())


def contrasts(values,tol=1.e-6):
    y,a,b,c=values
    require(min(values)>0. and all(math.isfinite(v) for v in values),'invalid result')
    return dict(first=a-y,second=b-y,both=c-y,interaction=c-a-b+y,
                beneficial=c<y-tol,both_orders=a>y+tol and b>y+tol,
                beyond=c<min(y,a,b)-tol,delayed=a>y+tol and c<y-tol,
                reversible=b<=c+tol and a>y+tol and c<y-tol,
                weak=a>=y-tol and b>=y-tol and c<y-tol,
                strict=a>y+tol and b>y+tol and c<y-tol,
                gain=1.-c/y)


def summary(rows):
    if not rows:return dict(n=0)
    d=[contrasts(x) for x in rows]
    result=dict(n=len(d))
    for k in d[0]:
        a=[r[k] for r in d]
        if isinstance(a[0],bool):result[k]=sum(a)
        else:result[k]=statistics.mean(a)
    return result


def mapped(h):
    if h.get('slack',-1.)>=0. and 0<h.get('area',0.):return h['area']


def square(item,label):
    names=['local',label+'1',label+'2',label+'12']
    if any(k not in item.get('arms',{}) for k in names):return
    arms=[item['arms'][k] for k in names]
    ledgers=[dict(h['edits']) for h in arms]
    # Verify the two edits are disjoint and the fourth vertex applies
    # exactly their union, including any return to the DP default.
    def diff(a,b):return {i for i in set(a)|set(b) if a.get(i)!=b.get(i)}
    before,u,v,after=ledgers
    x,y=diff(before,u),diff(before,v)
    require(len(x)==len(y)==1 and not x&y and diff(before,after)==x|y
            and diff(u,after)==y and diff(v,after)==x,'malformed intervention')
    keys=[entry['digest'] for entry in arms]
    return dict(graphs=keys,distinct=len(set(keys)),
                proxy=[entry['price'] for entry in arms],
                mapped=[mapped(item['measurements'][h]) for h in keys])


def account(z,routes,item,row,trial):
    data=[]
    for h in z['graphs']:
        key=(item['parent'],h,trial)
        value=routes.execute('select payload from vertices where parent=? and graph=? and trial=?',key).fetchone()
        if not value:return False
        r=json.loads(zlib.decompress(value[0]))
        require(r['source']==row['hash']==item['anchor'] and r['graph']==h,'route identity')
        data.append(r)
    require(len({(q['side'],q['spec'],q['top']) for q in data})==1,'geometry or specification drift')
    z['remapped']=[mapped(q['result_impl']) if q['verified'] else None for q in data]
    z['routed']=[mapped(q['physical']) if approved(q) else None for q in data]
    z['slack']=[q['physical']['slack'] if approved(q) else None for q in data]
    z['wires']=[q.get('wire_um') if approved(q) else None for q in data]
    z['vias']=[q.get('vias') if approved(q) else None for q in data]
    z['replay']=[sha(raw(q)) for q in data]
    return True


def audit(a):
    book=load(a.book)
    db=db_open(a.interventions)
    cfg=specification(book,a)
    validate(db,cfg)
    layouts=None
    if a.layout:
        require(a.platform,'supply physical platform')
        layouts=db_open(a.layout)
        validate(layouts,dict(protocol=cfg,platform=environment(a.platform),code=route_code()))
    counts=Counter()
    events=[]
    rows=book['parts'][a.part][:a.limit]
    for j,row in enumerate(rows):
        q=db.execute('select item from attempts where parent=? and fold=? and idx=?',
                (row['digest'],a.part,j)).fetchone()
        if not q:
            counts['missing_map']+=1
            continue
        item=json.loads(zlib.decompress(q[0]))
        require(item['parent']==row['digest'],'changed owner')
        counts.update(cpu_map=item.get('cpu',0.),n_map=len(item.get('measurements',{})))
        z=square(item,a.label)
        if z is None:
            counts['no_square']+=1
            continue
        z.update(parent=row['digest'],family=row['family'],idx=j)
        counts['squares']+=1
        if layouts:
            if not account(z,layouts,item,row,a.trial):
                counts['missing_route']+=1
                continue
            counts['complete']+=1
        events.append(z)
    fields=['proxy','mapped']+(['remapped','routed','wires','vias'] if layouts else [])
    stats={}
    for k in fields:
        valid=[r for r in events if all(x is not None and x>0 for x in r[k])]
        s=stats[k]=summary([r[k] for r in valid])
        s['four_graphs']=sum(r['distinct']==4 for r in valid)
        s['strict_ids']=[r['idx'] for r in valid if contrasts(r[k])['strict']]
        s['weak_ids']=[r['idx'] for r in valid if contrasts(r[k])['weak']]
    result=dict(version=code(),spec=cfg,part=a.part,prefix=len(rows),label=a.label,trial=a.trial,
                counts=counts,stats=stats,events=events)
    if a.complete:require(not counts['missing_map'] and not counts['missing_route'],'incomplete records')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('book','interventions'):p.add_argument(f,type=Path)
    for f in ('platform','layout','out'):p.add_argument('--'+f,type=Path)
    p.add_argument('--part',choices=['train','selection'],default='train')
    p.add_argument('--label',choices=['rise','flat'],default='rise')
    for f,n in dict(trial=0,limit=1511,first=32,second=512).items():p.add_argument('--'+f,type=int,default=n)
    p.add_argument('--complete',action='store_true')
    a=p.parse_args()
    r=audit(a)
    if a.out:a.out.write_bytes(raw(r))
    print(a.part,a.label,r['prefix'],dict(r['counts']))
    for name,s in r['stats'].items():
        print(name,{k:round(v,5) if isinstance(v,float) else v for k,v in s.items() if k!='weak_ids'})

