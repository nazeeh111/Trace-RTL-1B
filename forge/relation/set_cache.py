"""Precompute the fixed encoding of each fitting or development relation."""
from set_encoder import Backbone,REV,SHA,tag,signature,contextualize,torch
from trial import select
from rollout import digest
from pathlib import Path
from collections import defaultdict,Counter
from train_operand import host_bytes
import time,sqlite3,shutil,argparse,resource,numpy as np

def tasks(source,start,stop,fold,count):
    return [(key,seed,p) for key,seed,kind,p,ans in select(source,start,stop,fold,count)]

def open_db(path,q8):
    db=sqlite3.connect(path,timeout=60)
    db.executescript("""
    pragma journal_mode=WAL;
    create table if not exists meta(sha text,q8 int,features text);
    create table if not exists cache(tag text primary key,id text,fold text,seed int,n int,bits blob);
    create table if not exists timing(last text,cpu real,wall real,tokens int,tasks int,peak int);
    """)
    meta=SHA,int(q8),signature()
    previous=db.execute('select * from meta').fetchone()
    if previous and previous!=meta:raise ValueError('changed set encoder')
    if not previous:
        with db:db.execute('insert into meta values(?,?,?)',meta)
    return db
def read(db,p):
    row=db.execute('select n,bits from cache where tag=?',(tag(p),)).fetchone()
    if not row or row[0]!=len(p.inputs):raise ValueError('uncached input')
    return torch.from_numpy(np.frombuffer(row[1],dtype='<f2').reshape(row[0],2,2048).copy()).float()

def run(args):
    torch.set_num_threads(1)
    db=open_db(args.output,args.int8)
    t=time.process_time();w=time.monotonic()
    rows=[]
    seen=set()
    for fold,start,stop,count in args.fold:
        by_size=defaultdict(list)
        for key,seed,p in tasks(args.source,int(start),int(stop),fold,int(count)):
            k=tag(p)
            if k in seen:raise ValueError('duplicate problem')
            seen.add(k)
            prev=db.execute('select id,fold,seed from cache where tag=?',(k,)).fetchone()
            if prev is not None:
                if prev!=(key,fold,seed):raise ValueError('different split')
                continue
            by_size[len(p.inputs)].append((key,seed,p))
        for n in sorted(by_size):
            pairs=by_size[n]
            for i in range(0,len(pairs),args.batch):
                rows.append((fold,pairs[i:i+args.batch]))
    if not rows:
        print('cache complete',len(seen));return
    tokens=sum(len(r[2].inputs) for _,part in rows for r in part)
    ram=host_bytes()
    free=shutil.disk_usage(args.output.parent).free
    print('capacity',ram,free,tokens,'pending',sum(len(a) for _,a in rows),flush=True)
    if ram<(6 if args.int8 else 9)*1024**3 or free<1024**3+tokens*12500:raise MemoryError('capacity')
    base=Backbone(args.base,args.int8)
    print('loaded',REV,'q8',args.int8,round(time.process_time()-t,2),round(time.monotonic()-w,2),flush=True)
    total=0
    for j,(fold,part) in enumerate(rows):
        u=time.process_time();v=time.monotonic()
        hs=contextualize([p for _,_,p in part],base).half().numpy()
        n=len(part[0][2].inputs)
        with db:
            db.executemany('insert into cache values(?,?,?,?,?,?)',
                    [(tag(p),key,fold,seed,n,h.astype('<f2').tobytes()) for (key,seed,p),h in zip(part,hs,strict=True)])
            db.execute('insert into timing values(?,?,?,?,?,?)',(part[-1][0],time.process_time()-u,
                      time.monotonic()-v,n*len(part),len(part),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        total+=len(part)*n
        if j%4==0 or j==len(rows)-1:
            print('cached',fold,j+1,len(rows),'tokens',total,'CPU',round(time.process_time()-t,2),
                  'wall',round(time.monotonic()-w,2),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','base','output'):p.add_argument(k,type=Path)
    p.add_argument('--fold',nargs=4,action='append',required=True)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--int8',action='store_true')
    run(p.parse_args())
