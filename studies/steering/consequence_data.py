"""Counterfactual targets after one forced operation and two completions.

All operations share the same state. Pair order is deterministic. The
shuffled control flips orientation independently of the measured values.
No physical quantity enters a deployed neural input.
"""
from intervene import (settings,open_db,sha,raw,Path,read,fetch,check,expand,np,restore,trial)
from feedback import database,validate_graphs,canonical
from factors import normalized
from collections import Counter,defaultdict
import math
import hashlib

MODES=('early','final','flip','monotone','estimated','synthesis','placement','route','route_flip')


def loss(area,slack):
    check(0<area<1e7 and -100<slack<=2,'invalid measurement')
    return math.log(area)+(10 if slack<0 else 0)


def delta(v):
    check(len(v)==2,'branch count')
    return v[1]-v[0]


def signed(a):return int(a>0)-int(a<0)


def physical(r,record):
    if not r:return None
    check(r['record']==record['record'] and r['context']==record['context'],'misaligned physical observations')
    a=r['observations']
    arms=[]
    for label in ('actor1','rival1'):
        x=a[label]
        check(x['graph']==record['impl'][label]['graph'] and x['detailed'],'wrong graph')
        if not x['verified']:return None
        m=x['result_impl']
        q=x.get('layout',{})
        if not (q.get('verified') and q.get('cec') and q.get('violations')==0
                and q.get('electrical_violations')==0 and not q.get('error')):return None
        check(q['mapped']==m['sha'] and q['side']==x['side'] and q['spec']==x['spec']
              and q['source']==x['source'] and q['meets']==(q['slack']>=0),'routing data')
        before,after=q['placement_slack']
        arms.append([loss(m['area'],m['slack']),loss(q['area'],after),loss(q['area'],q['slack']),
                     after,q['slack'],m['area'],q['area'],q['side'],q['spec']])
    check(arms[0][-2:]==arms[1][-2:],'different constraints')
    return arms


def intervals(r,full=None):
    c=r['context']
    pick=lambda name:r['impl'][name]['mapped'][:2]
    levels=[[pick(prefix+suffix) for prefix in ('actor','rival')] for suffix in '01']
    before,after=[delta([loss(*v) for v in step]) for step in levels]
    reversal=before*after<0
    flip=-1 if int(sha(raw(['pair-flip-v1',r['record']['hash']]))[:8],16)%2 else 1
    # Suppress the credit for reversing the ordering while keeping each
    # measured example and each optimizer update in place.
    labels=dict(early=before,final=after,flip=after*flip,monotone=before if reversal else after,
                estimated=delta([math.log(max(1,x)) for x in c['estimates']]))
    if full is not None:
        labels.update(synthesis=delta([x[0] for x in full]),placement=delta([x[1] for x in full]),
                      route=delta([x[2] for x in full]))
        labels['route_flip']=labels['route']*flip
    return labels,dict(early=levels[0],final=levels[1],reversal=reversal,physical=full)


def observation(t,r):
    d=t.data
    c=r['context']
    for move in c['prefix']:d=expand(d,(tuple(move),)).children[0]
    opts=expand(d)
    i,j=c['ids']
    check(i!=j and len(d)==1<<c['k'] and raw([opts.moves[i],opts.moves[j]])==raw(c['moves']),'intervention ids')
    for branch,a in zip(('actor','rival'),c['moves'],strict=True):
        for suffix in '01':
            plan=r['impl'][branch+suffix]['plan']
            check(plan[:len(c['prefix'])+1]==c['prefix']+[a],'different decision')
    return normalized(opts.x),np.asarray([i,j],np.int64)


def load(a,part,limit,prove=False):
    book=read(a.book)
    conf=settings(book,a.actor)
    db=database(a.db,conf)
    if a.layouts:
        from consequence import flowstamp
        layouts=database(a.layouts,dict(policy=conf,physical=flowstamp(a.platform)))
    else:layouts=None
    if prove:
        from chooser import restore as policy,torch
        torch.set_num_threads(1)
        net,info=policy(a.actor)
    items=defaultdict(list)
    counts=Counter()
    digest=hashlib.sha256()
    records=[]
    for i,rec in enumerate(book['parts'][part][:limit]):
        r=fetch(db,rec)
        check(r,'missing pair '+str(i))
        t=restore(rec)
        digest.update(raw([rec['hash'],canonical(r['impl']),r['context']]))
        if prove:
            validate_graphs(t,r['impl'])
            programs,event=trial(t,net,int(rec['hash'][:12],16))
            check(raw(programs)==raw({k:v['plan'] for k,v in r['impl'].items()}) and
                  raw(event)==raw(r['context']),'different actor')
        full=None
        if layouts:
            row=fetch(layouts,rec)
            check(row,'missing physical trial '+str(i))
            full=physical(row,r)
            digest.update(raw([rec['hash'],full]))
            if full is None:
                counts.update(physical_failure=1)
                records.append(dict(index=i,failed=True))
                continue
        labels,terms=intervals(r,full)
        mode=a.mode if part=='train' else ('route' if layouts else 'final')
        x,ids=observation(t,r)
        gap=np.asarray([labels[mode],labels['final'],labels['early']],np.float32)
        context=r['context']
        row=dict(index=i,hash=rec['hash'],family=rec['family'],k=context['k'],
                 labels=labels,ids=ids.tolist(),prefix=context['prefix'],**terms)
        items[context['k']].append((x,ids,gap,len(records)))
        records.append(row)
        counts.update(count=1,reversals=int(terms['reversal']),after=int(labels['final']>0),
                      before=int(labels['early']>0),ties=int(labels['final']==0),
                      recover=int(labels['final']>0 and labels['early']<0),
                      changed=int(row['early']!=row['final']))
        if full:
            counts.update(map_route=int(labels['synthesis']*labels['route']<0),
                          timing_changes=sum(int((v[3]<0)!=(v[4]<0)) for v in full))
    check(counts['count']>0 and len(records)==limit,'insufficient labels')
    groups={}
    for k in sorted(items):groups[k]=tuple(np.stack(v) for v in zip(*items[k],strict=True))
    db.close()
    if layouts:layouts.close()
    return groups,dict(digest=digest.hexdigest(),counts=dict(counts),part=part,limit=limit),records


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['book','db','actor']:p.add_argument(field,type=Path)
    for field in ['layouts','platform']:p.add_argument('--'+field,type=Path)
    p.add_argument('--part',choices=['train','selection'],default='train')
    p.add_argument('--mode',choices=MODES,default='final')
    p.add_argument('--count',type=int,default=120)
    a=p.parse_args()
    print(load(a,a.part,a.count,True)[1])
