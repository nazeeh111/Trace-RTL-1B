"""Measured steering trajectories, indexed by their original parent.

Split membership comes from the pre-variant specification. Distinct
programs can have the same realized graph. We preserve that information
so that each implemented graph can be weighted just once.
"""
from collect_bus import (open_db,cfg,fetch,cpu,dump,load,Path,sha,raw,emit,verify,check,read,restore)
from feedback import database,canonical,validate_graphs
from rival import settings as rival
from intervene import settings as settings_actor
from factors import signature,path,np
from alternatives import summary,version as topology
import sqlite3
import zlib
import time
import argparse
from collections import Counter,defaultdict


def revision():
    return sha(Path(__file__).read_bytes()+(signature()+topology()).encode())


def graph_profile(g):
    a=summary(g)
    size=max(1,a['size'])
    return [np.log1p(size)/10,a['depth']/40,a['mux']/size,
            np.log1p(a['maxfan'])/8,np.log1p(a['logic'])/10,np.log1p(a['fan'])/10]


def replay(t,plans):
    cache={}
    # Plans are compared as complete trajectories. Never combine suffixes
    # from different states when associating actions with a mapped cost.
    check(len(plans)>0,'no proposals')
    seen={}
    for item in plans:
        for name,q in item['impl'].items():
            schedule=tuple(map(tuple,q['plan']))
            area,slack,digest=q['mapped']
            check(area>0 and -100<slack<=2 and len(digest)==64,'unchecked map')
            h=q['graph']
            check(seen.setdefault(h,(area,slack,digest))==(area,slack,digest),'different remap')
            if schedule in cache:
                check(cache[schedule]['graph']==h,'program identity')
                continue
            g=verify(t,emit(t,schedule))
            check(sha(g.binary())==h and tuple(g.score())==(q['size'],q['depth']),'different graph')
            x=path(t,schedule).astype('<f4')
            cache[schedule]=dict(plan=schedule,graph=h,mapped=q['mapped'],features=graph_profile(g),
                                 states=zlib.compress(x.tobytes(),3).hex())
    return list(cache.values())


def environment(a,book):
    sources=[(a.source,cfg(book),len(book['parts']['train']),len(book['parts']['selection']))]
    if a.rivals:sources.append((a.rivals,rival(book),a.expert,a.dev_expert))
    if a.rollouts:sources.append((a.rollouts,settings_actor(book,a.actor),a.own,a.dev_own))
    metadata=dict(generation=revision(),partitions=sha(raw(book)),
                  terms=[[q,train,dev] for _,q,train,dev in sources])
    return metadata,sources


def collect(a):
    book=read(a.book)
    meta,sources=environment(a,book)
    db=open_db(a.db,meta)
    banks=[(database(p,q),train,dev) for p,q,train,dev in sources]
    tick=cpu()
    start=time.monotonic()
    counts=Counter()
    for part in ('selection','train'):
        for i,rec in enumerate(book['parts'][part][:a.limit]):
            if fetch(db,rec):continue
            t=restore(rec)
            tasks=[fetch(s,rec) for s,train,dev in banks if i<(train if part=='train' else dev)]
            check(all(tasks),'missing measurement '+part+' '+str(i))
            rows=replay(t,tasks)
            graphs=Counter(v['graph'] for v in rows)
            info=dict(record=rec,rows=rows,inputs=[canonical(r['impl']) for r in tasks])
            with db:db.execute('insert into trials values(?,?,?,?)',(rec['hash'],part,i,dump(info)))
            counts.update(parents=1,programs=len(rows),graphs=len(graphs),late=sum(q['mapped'][1]<0 for q in rows))
            if counts['parents']<=3 or not counts['parents']%50:
                print(part,i,dict(counts),round(cpu()-tick,2),round(time.monotonic()-start,2),flush=True)
    print(dict(counts),round(cpu()-tick,2),round(time.monotonic()-start,2))


def open_sequence(db,book):
    handle=open_db(db)
    meta=load_cfg(handle)
    check(meta['partitions']==sha(raw(book)) and meta['generation']==revision()
      and meta['terms'][0][0]==cfg(book),'sequence version')
    return handle,meta


def load_cfg(db):
    import json
    return json.loads(db.execute('select content from setup where idx=0').fetchone()[0])


def states(row):
    x=np.frombuffer(zlib.decompress(bytes.fromhex(row['states'])),'<f4').reshape(-1,64)
    check(len(x)==len(row['plan']) and np.isfinite(x).all(),'states')
    return x


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','source'):p.add_argument(k,type=Path)
    for k in ('rivals','rollouts','actor'):p.add_argument('--'+k,type=Path)
    for k,v in dict(limit=840,expert=192,dev_expert=48,own=144,dev_own=96).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    collect(p.parse_args())
