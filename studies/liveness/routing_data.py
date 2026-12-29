"""Prepare last-use supervision in the existing V2 expert partition.

The source contains paths that were submitted to an exact truth-table
interpreter. Each target is a *set* of ready operations with signed
operands and a retention mask. A witness does not certify optimality.
Original functions precede variants. Drop identical exposed input states
and exclude local relations matching the public cofactor guard. Internal
validation also excludes every guard in the new fitting prefix.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'microcode'))
from lesson import (read,metadata,table,Problem,check,time,resource,json,torch,Counter,
                sha,raw,argparse,np,sqlite3,zlib,defaultdict,code as teacher)
from fusion import (Tree,Empty,encode,indices,observe,signature,sizes,Transformer,
              file_sha,read as weights,restore,snapshot,store,SPARSE)
from switch_live import moments
from switch_model import parameters,part_name,expand,compress
from survival import contract,invariant
from fold_guard import read_index
from retirement import tensor as retention,moves
import itertools

BASE=HERE.parent/'expert/results/sparse2'
INDEX=BASE/'policy.safetensors'


def code():return sha(Path(__file__).read_bytes()+(teacher()+signature()).encode())


def task(entry):
    x,y=entry[:2]
    p=Problem(tuple(x),tuple(y),y[0]|y[1]|y[2]|y[3])
    return p.inputs,p


def compact(items,tree):
    x=torch.from_numpy(encode(list(map(task,items)),Empty()))
    return tree(moments(x))


def begin(f,cfg):
    db=sqlite3.connect(f,timeout=90)
    db.executescript("""
        pragma journal_mode=wal;
        create table if not exists data (i integer primary key,stats blob);
        create table if not exists header (i integer primary key,tag blob);
        create table if not exists records (i int,part int,n int,m int,digest text,body blob,primary key(i,part,n));
        create index if not exists slots on records(part,n);
    """)
    with db:db.execute('insert or ignore into header values(0,?)',(raw(cfg),))
    check(db.execute('select tag from header where i=0').fetchone()[0]==raw(cfg),'configuration mismatch')
    return db


def cached(db,i,seen):
    v=db.execute('select stats from data where i=?',(i,)).fetchone()
    if not v:return
    rows=json.loads(v[0])
    for k in ('cases','guard'):seen[k].update(rows[k])
    return rows['stats']


def prepare(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,=table([a.data])
    meta=json.loads(metadata(data))
    check(meta['engine']==teacher() and not meta['assets'],'require unscored witnesses')
    chunk=meta['chunk']
    check(0<a.fit<a.end and a.fit%chunk==a.end%chunk==0,'limits')
    header,q=weights(INDEX)
    count=header['parameters']['experts']
    tree=Tree(q['routing'],count)
    widths=defaultdict(int)
    blocked=read_index()
    blocks=data.execute('select i,n,m,h from states where i<? order by i,n',(a.end,)).fetchall()
    check(set(v[0] for v in blocks)==set(range(0,a.end,chunk)),'incomplete lessons')
    cfg=dict(engine=code(),source=sha(raw([meta,blocks])),fit=a.fit,end=a.end,
         guard=sha(raw(sorted(blocked))),chunk=chunk,index=file_sha(INDEX),experts=count)
    db=begin(a.out,cfg)
    seen=dict(cases=set(),guard=set())
    totals=Counter()
    print(sha(raw(cfg)),count,chunk,flush=True)
    for i in range(0,a.end,chunk):
        if i==a.fit:blocked.update(seen['guard'])
        prev=cached(db,i,seen)
        if prev:
            totals.update(prev)
            continue
        t=time.process_time()
        groups=defaultdict(list)
        stats=Counter()
        add=dict(cases=[],guard=[])
        for n,batch,_ in read(data,i):
            rows=[]
            for entry in batch:
                x,y,axes,step,left,price,target=entry
                stats['raw']+=1
                key=sha(raw([x,y]))
                if key in seen['cases']:
                    stats['dup']+=1
                    continue
                inputs,p=task(entry)
                view,_=contract(p,inputs,False)
                check(view is not None and n==len(inputs),'invalid relation')
                tag=invariant(n,view.allowed)
                if tag in blocked:
                    stats['blocked']+=1
                    continue
                check(len(set(target))==len(target)>0 and all(0<=k<10*n*(n-1) for k in target),'bad choices')
                seen['cases'].add(key)
                seen['guard'].add(tag)
                add['cases'].append(key)
                add['guard'].append(tag)
                rows.append(entry)
            for j in range(0,len(rows),160):
                items=rows[j:j+160]
                ids=compact(items,tree)
                for r,u in zip(ids,items,strict=True):
                    groups[int(r)//32,n].append((int(r),u))
                    stats.update(rows=1,root=int(u[3]==0),keep=any(h%4!=0 for h in u[6]),
                         live=n,applicable=len(u[6]))
        updates=[]
        for (part,n),entries in sorted(groups.items()):
            b=zlib.compress(raw(entries),4)
            updates.append((i,part,n,len(entries),sha(b),b))
        stats.update(cpu=time.process_time()-t)
        totals.update(stats)
        with db:
            db.executemany('insert into records values(?,?,?,?,?,?)',updates)
            db.execute('insert into data values(?,?)',(i,raw(dict(stats=dict(stats),**add))))
        if i<2*chunk or (i+chunk)%128==0:print(i,dict(totals),flush=True)
    for fold,a0,a1 in (('fit',0,a.fit),('valid',a.fit,a.end)):
        bins=Counter()
        for h,b in db.execute('select digest,body from records where i>=? and i<?',(a0,a1)):
            check(sha(b)==h,'changed group')
            bins.update(t[0] for t in json.loads(zlib.decompress(b)))
        print(fold,len(bins),sum(bins.values()),sorted(bins.values())[:5],bins.most_common(3),flush=True)
    print(dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fit',type=int,default=1024)
    p.add_argument('--end',type=int,default=1216)
    prepare(p.parse_args())
