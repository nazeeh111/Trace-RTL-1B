"""Turn verified decoder trajectories into simultaneous gate-and-use labels.

A label covers all currently ready gates of the witnessed program. The
objective learns how long to preserve each operand. After pruning a
program, verify it and recompute all last uses before assigning labels.
"""
from pair_server import (Path,check,time,resource,json,torch,Counter,sha,raw,argparse,program,visits)
from fast_policy import build,code as frozen
from sweep import questions,Problem,Solution,sqlite3,np,zlib,defaultdict,code as generator
from survival import frontier,code as trajectory
from retirement import tensor
import random


def code():return sha(Path(__file__).read_bytes()+(trajectory()+generator()+frozen()).encode())


def table(paths):
    return [sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=120) for p in paths]


def labels(paths,tasks):
    group=defaultdict(list)
    keys=tuple(tasks)
    for z in paths:
        for start in range(0,len(keys),256):
            batch=keys[start:start+256]
            args=','.join('?' for _ in batch)
            rows=z.execute('select id,proof from labels where id in ('+args+')',batch).fetchall()
            check(len(rows)==len(batch),'incomplete search labels')
            for k,b in rows:
                if b is None:continue
                gates,roots=json.loads(b)
                w=Solution(tuple(map(tuple,gates)),tuple(roots)).verify(tasks[k])
                group[k].append(w)
    return group


def price(z):return sum(6 if op==4 else 3 for _,_,op in z.gates)


def states(data,paths,i,last,done):
    tasks=questions(data,i,last)
    ok={k:p for k,p in tasks.items() if k not in done}
    answers=labels(paths,ok)
    groups=defaultdict(list)
    stats=Counter(tasks=len(ok),solved=len(answers))
    for k,p in sorted(ok.items()):
        if k not in answers:continue
        w=min(answers[k],key=lambda z:(price(z),len(z.gates),z.gates,z.roots))
        stats.update(gates=len(w.gates),charge=price(w))
        for step,q,left,ready in frontier(p,w):
            n=len(q.inputs)
            groups[n].append((q,p.inputs[:2],step,left,price(Solution(w.gates[step:],w.roots)),ready))
            stats.update(states=1,actions=n*(n-1)*5//2,inputs=n*2,initial=step==0,choices=len(ready),
                       saved=sum(bool(v%4) for v in ready),saveboth=sum(v%4==3 for v in ready))
    done.update(tasks)
    return groups,stats


def predict(model,batch):
    if model is None:return None
    x=[(q.inputs,q) for q,*_ in batch]
    scores=[]
    for i in range(0,len(x),192):
        z=model.model.predict(x[i:i+192])
        n=len(x[0][0])
        ix=[5*(a*n+b)+op for a in range(n) for b in range(a+1,n) for op in range(5)]
        scores.append(z[:,ix])
    out=np.concatenate(scores)
    check(np.isfinite(out).all() and abs(np.exp(out).sum(1)-1).max()<1e-4,'prior logits')
    return out.clip(-60,0).astype('<f2')


def encode(rows,model):
    blocks=[]
    for n,batch in sorted(rows.items()):
        scores=predict(model,batch)
        a=zlib.compress(raw([[q.inputs,q.allowed,axes,d,l,c,y] for q,axes,d,l,c,y in batch]),4)
        b=zlib.compress(scores.tobytes(),1) if scores is not None else b''
        blocks.append((n,len(batch),a,b,sha(a+b)))
    return blocks


def read(db,k):
    for n,m,a,b,h in db.execute('select n,m,a,b,h from states where i=? order by n',(k,)):
        check(sha(a+b)==h,'corrupt state cache')
        batch=json.loads(zlib.decompress(a))
        check(len(batch)==m,'cache length')
        prior=np.frombuffer(zlib.decompress(b),'<f2').reshape(m,n*(n-1)*5//2) if b else None
        yield n,batch,prior


def metadata(db):return db.execute('select value from identity').fetchone()[0]


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(419)
    torch.use_deterministic_algorithms(True)
    data,*paths=table([a.db,*a.teachers])
    check(a.end%a.chunk==0,'alignment')
    model,assets=(None,{}) if a.prior=='none' else build(program(a.prior))
    if model:model.model.capacity=a.cache
    db=sqlite3.connect(a.out,timeout=120)
    db.execute('pragma journal_mode=wal')
    meta=raw(dict(engine=code(),assets=assets,chunk=a.chunk,source=metadata(data),
               teachers=[metadata(z) for z in paths]))
    print(sha(meta),a.prior,flush=True)
    with db:
        db.execute('create table if not exists identity (value blob primary key)')
        db.execute('create table if not exists batches (i integer primary key,stats blob)')
        db.execute('create table if not exists states (i integer,n integer,m integer,a blob,b blob,h text,primary key(i,n))')
        if not db.execute('select 1 from identity').fetchone():db.execute('insert into identity values(?)',(meta,))
    check(metadata(db)==meta,'incompatible curriculum')
    done=set()
    bins=Counter()
    for i in range(0,a.end,a.chunk):
        if db.execute('select 1 from batches where i=?',(i,)).fetchone():
            done.update(questions(data,i,i+a.chunk))
            continue
        tick=time.process_time()
        wall=time.monotonic()
        batch,stats=states(data,paths,i,i+a.chunk,done)
        before=visits(model) if model else Counter()
        stamp=time.process_time()
        chunks=encode(batch,model)
        usage=dict(visits(model)-before) if model else {}
        stats.update(cpu=time.process_time()-tick,prior=time.process_time()-stamp,
              wall=time.monotonic()-wall)
        bins.update(stats)
        with db:
            db.executemany('insert into states values(?,?,?,?,?,?)',[(i,*r) for r in chunks])
            db.execute('insert into batches values(?,?)',(i,raw(dict(counts=dict(stats),experts=usage))))
        if i<3*a.chunk or i//a.chunk%4==3:print(i,dict(bins),flush=True)
    print(dict(bins),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','out'):p.add_argument(k,type=Path)
    p.add_argument('teachers',type=Path,nargs='+')
    p.add_argument('--prior',default='quantized',choices=['none','quantized','disabled','permuted'])
    for k,v in dict(end=128,chunk=8,cache=128).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
