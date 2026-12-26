"""Collect synthesis and static timing labels for complete steering programs."""
import argparse
from itertools import islice
import json
import random
import sqlite3
import time
import zlib

from routing import (FORGE,Path,raw,sha,sys,check,emit,verify,mutate,uniform,actions,version)
from tablegen import read,restore
sys.path.insert(0,str(FORGE/'order'))
from map_cost import measured,cpu,stamp


def seeds(t):
    rng=random.Random('steering-exploration-1/'+t.digest())
    n=t.selectors
    result={f'fixed-{1<<w}-{r}':uniform(n,w,r) for w in (1,2,3) for r in (0,1)}
    def sample(mode):
        k=n
        out=[]
        while k:
            opts=[a for a in actions(k) if mode==2 or
                  not a[1] and (mode or a[0].bit_count()==1)]
            a=rng.choice(opts)
            k-=a[0].bit_count()
            out.append(a)
        return tuple(out)
    for mode in (0,1,2):
        for i in range(2):
            for _ in range(32):
                cand=sample(mode)
                if cand not in result.values():break
            result[f'sample-{mode}-{i}']=cand
    return result


def execute(t,plans,previous=()):
    """Prove, then measure. Reuse only bit-identical networks of this parent."""
    result={}
    graphs={}
    cache={row['graph']:row['mapped'] for row in previous}
    start=cpu()
    for key,moves in plans.items():
        g=verify(t,emit(t,moves))
        h=sha(g.binary())
        if h not in cache:graphs[h]=g
        result[key]=dict(plan=moves,graph=h,size=len(g.gates)-g.n-1,depth=max(g.level[v//2] for v in g.out))
    compiled=cpu()
    remaining=iter(graphs)
    # Bound the total number of live constraints per process.
    while todo:=list(islice(remaining,min(12,max(1,768//t.width)))):
        rows=measured([graphs[h] for h in todo])
        for h,triple in zip(todo,rows,strict=True):
            check(triple[0]>0 and -100<triple[1]<=2 and len(triple[2])==64,'mapper')
            cache[h]=triple
    for row in result.values():row['mapped']=cache[row['graph']]
    return dict(impl=result,mapped=len(graphs),compile_cpu=compiled-start,map_cpu=cpu()-compiled)


def dump(obj):return zlib.compress(raw(obj),4)


def load(obj):return json.loads(zlib.decompress(obj))


def open_db(path,cfg=None):
    db=sqlite3.connect('file:'+path.absolute().as_posix()+('?mode=ro' if cfg is None else ''),uri=True,timeout=120)
    if cfg is None:return db
    db.execute("pragma journal_mode=wal")
    db.execute("create table if not exists setup (idx integer primary key,content blob not null)")
    db.execute("create table if not exists trials (parent text primary key,part text,idx integer,body blob)")
    with db:
        db.execute("insert or ignore into setup values(0,?)",(raw(cfg),))
    check(db.execute('select content from setup where idx=0').fetchone()[0]==raw(cfg),'resume provenance')
    return db


def cfg(manifest):
    return dict(book=sha(raw(manifest)),router=version(),technology=stamp(),collector=sha(Path(__file__).read_bytes()))


def fetch(db,r):
    x=db.execute('select body from trials where parent=?',(r['hash'],)).fetchone()
    if not x:return
    item=load(x[0])
    check(item['record']==r,'parent mismatch')
    return item


def collect(db,book,part,limit,lane,lanes,generate,previous=None):
    check(0<=lane<lanes and limit>0,'range')
    begin=time.monotonic()
    tick=cpu()
    count=measures=0
    for i,rec in enumerate(book['parts'][part][:limit]):
        if i%lanes!=lane or fetch(db,rec) is not None:continue
        t=restore(rec)
        old=[] if previous is None else fetch(previous,rec)['impl'].values()
        t0=cpu()
        plans=generate(t)
        policy=cpu()-t0
        result=execute(t,plans,old)
        result.update(policy_cpu=policy,record=rec)
        with db:db.execute('insert into trials values(?,?,?,?)',(rec['hash'],part,i,dump(result)))
        count+=1
        measures+=result['mapped']
        if count<=3 or count%10==0:
            first=next(iter(result['impl'].values()))['mapped'][0]
            best=min(v['mapped'][0] for v in result['impl'].values() if v['mapped'][1]>=0) if any(
                v['mapped'][1]>=0 for v in result['impl'].values()) else None
            print(part,i,count,measures,round(cpu()-tick,3),round(time.monotonic()-begin,3),rec['family'],first,best,flush=True)
    print('finished',part,count,measures,round(cpu()-tick,3),round(time.monotonic()-begin,3),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--part',choices=['train','selection'],default='train')
    p.add_argument('--limit',type=int,default=1<<20)
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--lanes',type=int,default=1)
    return p


if __name__=='__main__':
    a=parser().parse_args()
    book=read(a.book)
    collect(open_db(a.db,cfg(book)),book,a.part,a.limit,a.lane,a.lanes,seeds)
