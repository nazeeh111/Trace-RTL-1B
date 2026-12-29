"""Approximate multi-output search with verified positive trajectories.

Store actual programs, never a feasibility label for an unsolved task.
The price is a pre-mapping proxy. Truth tables are at most 64 rows.
"""
from certify import (Problem,Solution,sha,raw,json,sqlite3,zlib,time,resource,argparse,check,
                     np,Counter,defaultdict,Path,questions,code as grammar)
from functools import lru_cache
import ctypes as C
HERE=Path(__file__).resolve().parent


def code():return sha(Path(__file__).read_bytes()+(HERE/'sweep.cpp').read_bytes()+
                     (HERE/'certify.py').read_bytes()+grammar().encode())


@lru_cache(None)
def backend():
    f=C.CDLL(str(HERE/'_sweep.so')).generate
    f.argtypes=[C.c_int]*5+[C.c_void_p]*3
    f.restype=C.c_int
    return f


def generation(batch,limit=10,beam=10,mode=0):
    n=len(batch[0].inputs)
    b=len(batch)
    check(all(len(v.inputs)==n and v.mask.bit_length()<=64 and not v.mask&(v.mask+1) for v in batch),'dimensions')
    x=np.array([v.allowed+v.inputs for v in batch],np.uint64)
    out=np.zeros((b,34),np.int32)
    counts=np.zeros((b,5),np.uint64)
    check(backend()(b,n,limit,beam,mode,*(a.ctypes.data for a in (x,out,counts)))==1,'native error')
    for p,v,c in zip(batch,out.tolist(),counts.tolist(),strict=True):
        d,a,b,cost=v[:4]
        check((d==-1)==(c[-1]==0),'inconsistent completion')
        if d<0:
            yield None,c
            continue
        check(0<=d<=limit,'bad length')
        w=Solution(tuple(tuple(v[4+3*j:7+3*j]) for j in range(d)),(a,b))
        r=w.verify(p).prune(n).verify(p)
        check(sum(6 if k==4 else 3 for i,j,k in r.gates)==cost,'billing')
        yield r,c


def solve(tasks,a):
    groups=defaultdict(list)
    for k,p in tasks.items():groups[len(p.inputs)].append(k)
    rows=[]
    for n,keys in sorted(groups.items()):
        for off in range(0,len(keys),a.batch):
            batch=keys[off:off+a.batch]
            result=generation([tasks[k] for k in batch],a.limit,a.beam,a.mode)
            for k,(z,c) in zip(batch,result,strict=True):
                ans=raw([z.gates,z.roots]) if z else None
                rows.append((k,-1 if z is None else len(z.gates),ans,*c))
    return rows


def connect(a):
    source=sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro',uri=True,timeout=100)
    src=source.execute('select value from identity').fetchone()[0]
    opts=sha(raw([code(),src,a.limit,a.beam,a.mode,a.chunk]))
    db=sqlite3.connect(a.out,timeout=100)
    db.execute('pragma journal_mode=wal')
    with db:
        db.execute('create table if not exists identity (name text primary key,value text)')
        db.execute('create table if not exists labels (id text primary key,d integer,proof blob,expanded integer,'
                 'trials integer,possible integer,moved integer,solved integer)')
        db.execute('create table if not exists batches (i integer primary key,cpu real,wall real,n integer)')
        db.execute("insert or ignore into identity values ('engine',?)",(opts,))
    check(db.execute("select value from identity where name='engine'").fetchone()==(opts,),'resume settings')
    return db,source


def run(a):
    db,source=connect(a)
    check(a.start%a.chunk==a.end%a.chunk==0,'block bounds')
    total=Counter()
    known=set(k for k, in db.execute('select id from labels'))
    for i in range(a.start,a.end,a.chunk*a.stride):
        if db.execute('select 1 from batches where i=?',(i,)).fetchone():continue
        t=time.process_time()
        wall=time.monotonic()
        tasks=questions(source,i,i+a.chunk)
        fresh={k:v for k,v in tasks.items() if k not in known}
        rows=solve(fresh,a)
        elapsed=time.process_time()-t
        with db:
            db.executemany('insert or ignore into labels values(?,?,?,?,?,?,?,?)',rows)
            db.execute('insert into batches values(?,?,?,?)',(i,elapsed,time.monotonic()-wall,len(rows)))
        known.update(fresh)
        total.update(n=len(rows),trials=sum(v[4] for v in rows),cpu=elapsed)
        total.update(str(v[1]) for v in rows)
        if i-a.start<2*a.chunk*a.stride or ((i-a.start)//(a.chunk*a.stride))%8==7:print(i,dict(total),flush=True)
    print(dict(total),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=128,batch=64,chunk=8,beam=10,mode=0,stride=1,limit=10).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
