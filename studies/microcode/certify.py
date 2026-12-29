"""Bounded labels from arbitrary reachable rows of the slice decoder.

Full truth rows absent in the question accept every pair. Full-domain
proofs are restricted to the given grammar, gate and live-signal bounds.
Verify every witness against the original compressed question.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'expert'))
from lifetime import Problem,Solution,axes,solve,sha,check,np,code
import json,sqlite3,zlib,time,resource,argparse
from collections import Counter,defaultdict


def lift(p):
    m,x=axes(len(p.inputs))
    y=[m]*4
    seen=set()
    for j in range(p.mask.bit_length()):
        k=sum((u>>j&1)<<i for i,u in enumerate(p.inputs))
        check(k not in seen,'noncanonical rows')
        seen.add(k)
        for t,v in enumerate(p.allowed):
            if not v>>j&1:y[t]^=1<<k
    return Problem(x,tuple(y),m)


def decode(data):
    x,y,m=data
    return Problem(tuple(x),tuple(y),m)


def raw(x):return json.dumps(x,separators=(',',':'),sort_keys=True).encode()


def answers(tasks,a):
    groups=defaultdict(list)
    for k,p in tasks.items():groups[len(p.inputs)].append(k)
    for n,keys in groups.items():
        for off in range(0,len(keys),a.batch):
            batch=keys[off:off+a.batch]
            d,x,c,w,stats,cut=solve([lift(tasks[k]) for k in batch],a.limit,a.cap)
            for i,k in enumerate(batch):
                proof=None
                if w[i]:
                    r=w[i].verify(tasks[k])
                    proof=[r.gates,r.roots,[[int(j),int(c[i,j])] for j in np.flatnonzero(c[i]!=255)]]
                yield k,int(d[i]),int(cut[i]),int(stats[i,0]),raw(proof)


def connect(a):
    source=sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro',uri=True,timeout=100)
    src=source.execute('select value from identity').fetchone()[0]
    opts=sha(raw([code(),sha(Path(__file__).read_bytes()),src,a.limit,a.cap]))
    db=sqlite3.connect(a.out,timeout=100)
    db.execute('pragma journal_mode=wal')
    with db:
        db.execute('create table if not exists identity (name text primary key,value text)')
        db.execute('create table if not exists labels (id text primary key,d integer,cut integer,tries integer,proof blob)')
        db.execute('create table if not exists batches (i integer primary key,cpu real,wall real,n integer)')
        db.execute("insert or ignore into identity values ('engine',?)",(opts,))
    check(db.execute("select value from identity where name='engine'").fetchone()==(opts,),'resume settings')
    return db,source


def questions(source,lo,hi):
    tasks={}
    rows=source.execute('select item from cases where i>=? and i<? order by i',(lo,hi)).fetchall()
    check(len(rows)==hi-lo,'incomplete source at '+str(lo))
    for body, in rows:tasks.update(json.loads(zlib.decompress(body))['questions'])
    return {k:decode(v) for k,v in tasks.items()}


def run(a):
    db,source=connect(a)
    total=Counter()
    known=set(k for k, in db.execute('select id from labels'))
    for i in range(a.start,a.end,a.chunk):
        if db.execute('select 1 from batches where i=?',(i,)).fetchone():continue
        t=time.process_time()
        wall=time.monotonic()
        tasks=questions(source,i,min(i+a.chunk,a.end))
        fresh={k:v for k,v in tasks.items() if k not in known}
        rows=list(answers(fresh,a))
        elapsed=time.process_time()-t
        with db:
            db.executemany('insert or ignore into labels values(?,?,?,?,?)',rows)
            db.execute('insert into batches values(?,?,?,?)',(i,elapsed,time.monotonic()-wall,len(rows)))
        known.update(fresh)
        total.update(n=len(rows),trials=sum(v[3] for v in rows),cpu=elapsed)
        total.update(str(v[1]) for v in rows)
        if i-a.start<2*a.chunk or (i//a.chunk)%8==7:print(i,dict(total),flush=True)
    print(dict(total),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=128,batch=64,chunk=8,cap=35000,limit=7).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
