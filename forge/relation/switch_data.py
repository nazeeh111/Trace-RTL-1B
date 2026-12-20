"""Prepare verified action states for conditional pretraining.

The shared encoder was pretrained on one source per training parent.
Here we include every distinct problem after deduplication. A row is
assigned before taking its trajectory. This code needs no external model.
"""
from bank import labels,fold_batch,unpack,compress,stamp
from operand import PURE,Empty,fingerprint
from corpus import identity,read,version
from pathlib import Path
from collections import defaultdict,Counter
import argparse,resource,time,hashlib,sqlite3,torch,shutil,json

def digest(b):
    return hashlib.sha256(b).hexdigest()

def code():
    return digest(Path(__file__).read_bytes()+stamp().encode()+fingerprint().encode())

def batches(path,stop,fold,count):
    limit=count if count else -1
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        if db.execute('select code from meta').fetchone()!=(version(),):raise ValueError('corpus identity')
        if db.execute('select max(seed) from seen').fetchone()[0]<stop:raise ValueError('incomplete corpus')
        query='select id,seed,kind,body from examples where seed<? and fold=? order by id limit ?'
        yield from db.execute(query,(stop,fold,limit))

def run(args):
    torch.set_num_threads(1)
    available=shutil.disk_usage(args.out.parent).free
    if not args.out.exists() and available<4*1024**3:raise OSError('scratch space')
    db=sqlite3.connect(args.out)
    db.executescript('''
    create table if not exists meta(code text,config text);
    create table if not exists chunks(fold text,i int,tag text,summary text,cpu real,wall real,
                                       primary key(fold,i));
    create table if not exists examples(fold text,i int,n int,hash text,data blob,primary key(fold,i,n));
    create table if not exists splits(fold text primary key,tag text,n int);
    ''')
    cfg=json.dumps({k:getattr(args,k) for k in ('stop','batch','fit','dev','mixed')},sort_keys=True)
    old=db.execute('select * from meta').fetchall()
    if old:
        if old!=[(code(),cfg)]:raise ValueError('cache configuration')
    else:
        with db:db.execute('insert into meta values(?,?)',(code(),cfg))
    t=time.process_time();w=time.monotonic()
    seen=set();groups=defaultdict(set)
    for fold in ('dev','fit','mixed'):
        data=list(batches(args.source,args.stop,fold,getattr(args,fold)))
        if not data:raise ValueError('empty fold')
        all_tags=hashlib.sha256()
        stats=Counter()
        for lo in range(0,len(data),args.batch):
            rows=data[lo:lo+args.batch]
            for key,seed,kind,body in rows:
                if key in seen or (kind in ('blend','mix'))!=(fold=='mixed'):
                    raise ValueError('split violation')
                seen.add(key);groups[seed].add(fold)
            key=digest(repr(rows).encode())
            all_tags.update(key.encode())
            exists=db.execute('select tag,summary from chunks where fold=? and i=?',(fold,lo)).fetchone()
            if exists:
                if exists[0]!=key:raise ValueError('changed data')
                stats.update(json.loads(exists[1]))
                continue
            begin=time.process_time();start=time.monotonic()
            batch=defaultdict(list)
            count=Counter(tasks=len(rows))
            with db:
                for tag,seed,kind,body in rows:
                    p,inc=read(body)
                    if tag!=identity(p):raise ValueError('incorrect row')
                    count.update(coupled=int(not p.cartesian()),exact=int(p.exact()))
                    for q in labels(p,inc,tag):batch[len(q[0])].append(q)
                for n,states in sorted(batch.items()):
                    x,y=fold_batch(states,Empty())
                    if not all(y.any(1)):raise ArithmeticError('empty supervision')
                    raw=compress(x.reshape(-1,x.shape[-1]),y.ravel())
                    packed=unpack(raw)
                    if len(packed[0])!=y.size:raise ArithmeticError('codec')
                    db.execute('insert into examples values(?,?,?,?,?)',(fold,lo,n,digest(raw),raw))
                    count.update(states=len(y),tokens=2*n*len(y),actions=y.size,bytes=len(raw))
                db.execute('insert into chunks values(?,?,?,?,?,?)',
                           (fold,lo,key,json.dumps(count),time.process_time()-begin,time.monotonic()-start))
            stats.update(count)
            if lo%(args.batch*12)==0:
                print(fold,lo,stats['states'],stats['actions'],round(time.process_time()-t,2),
                      round(time.monotonic()-w,2),flush=True)
        record=(fold,all_tags.hexdigest(),len(data))
        stored=db.execute('select * from splits where fold=?',(fold,)).fetchone()
        if stored:
            if stored!=record:raise ValueError('split manifest')
        else:
            with db:db.execute('insert into splits values(?,?,?)',record)
        print(fold,dict(stats),record[1],flush=True)
    if not all(len(s)==1 for s in groups.values()):raise ValueError('overlapping parents')
    print('complete',len(groups),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

def stream(path,fold):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        if db.execute('select code from meta').fetchall()!=[(code(),)]:raise ValueError('training stream version')
        tag=db.execute('select tag from splits where fold=?',(fold,)).fetchone()
        if not tag:raise ValueError('incomplete split')
        for part,n,k,b in db.execute('select i,n,hash,data from examples where fold=? order by i,n',(fold,)):
            if digest(b)!=k:raise ValueError('corrupt chunk')
            x,y=unpack(b)
            m=5*n*(n-1)//2
            yield part,n,k,torch.from_numpy(x.copy()).view(-1,m,53),torch.from_numpy(y.copy()).bool().view(-1,m)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','out'):p.add_argument(name,type=Path)
    for k,v in dict(stop=1190,batch=384,fit=0,dev=3072,mixed=8192).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
