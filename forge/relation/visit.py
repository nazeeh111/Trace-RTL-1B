"""Teach at actual beam states. Keep exact bounded failures as censored labels.

State enumeration calls the issued production search. A frozen compact
network proposes steps. The oracle observes complete row constraints and
enumerates shortest AND/XOR continuations, without pruning by policy score.
"""
from switch_data import batches,digest
from operand import Policy,Empty,torch,fingerprint
from package import sha
from completions import optimal
from shrink import solve
from corpus import read,identity
from specification import Problem
from collections import Counter,defaultdict
from pathlib import Path
import json,time,resource,zlib,sqlite3,shutil,argparse

def version():
    p=Path(__file__)
    keys=[p,p.with_name('shrink.py'),p.with_name('terminal.cpp'),p.with_name('completions.py'),p.with_name('suffix.cpp')]
    return digest(b''.join(x.read_bytes() for x in keys)+fingerprint().encode())

def key(live,p):
    a,b,c,d=p.allowed
    best=min(tuple(row[i^flip] for i in range(4))
             for row in ((a,b,c,d),(a,c,b,d)) for flip in range(4))
    return digest(repr((sorted(min(x,x^p.mask) for x in live),best)).encode())

class Capture:
    def __init__(self,policy):
        self.policy=policy
        self.records=defaultdict(list)
    def predict(self,batch):
        for x,p in batch:self.records[id(p)].append(x)
        return self.policy.predict(batch)

def trace(items,model,cfg,done):
    tracer=Capture(model)
    tasks=[]
    for tag,seed,kind,body in items:
        p,a=read(body)
        if identity(p)!=tag:raise ValueError('changed problem')
        tasks.append((p,min(len(a.gates),cfg.limit)))
    programs,used=solve(tasks,tracer,policy=1,beam=cfg.beam,limit=cfg.limit)
    rows=defaultdict(list)
    counts=Counter(parents=len(items),visited=sum(used))
    visited=[]
    for (tag,seed,kind,_),(p,_),ans,n in zip(items,tasks,programs,used,strict=True):
        states=tracer.records[id(p)]
        if len(states)!=n:raise ArithmeticError('incomplete trace')
        for s in ans:s.verify(p)
        counts['proposer_solved']+=int(bool(ans))
        # Keep the root and a content-ordered sample of visited branches.
        table={}
        for x in states:
            if len(x)>cfg.arity or p.mask.bit_length()>256:
                counts['large']+=1
                continue
            code=key(x,p)
            table.setdefault(code,x)
        ranked=sorted(table.items(),key=lambda entry:(entry[1]!=p.inputs,entry[0]))
        for code,x in ranked[:cfg.branches+1]:
            if code in done:
                counts['duplicate']+=1
                continue
            done.add(code);visited.append(code)
            rows[len(x)].append((tag,seed,kind,p,x,x==p.inputs))
    out=[]
    for n,group in sorted(rows.items()):
        horizon=3 if n<=cfg.three else 2
        distance,values=optimal([(x,p) for _,_,_,p,x,_ in group],horizon)
        for (tag,seed,kind,p,x,root),d,b in zip(group,distance,values,strict=True):
            if d not in (-1,2,3):raise ArithmeticError('search expanded a terminal')
            counts.update(states=1,roots=int(root),actions=len(b),tokens=2*n)
            counts[(('root' if root else 'branch')+'-')+('unknown'+str(horizon) if d<0 else str(d))]+=1
            out.append((tag,seed,kind,x,p.allowed,p.mask,int(d),horizon,b.tobytes().hex(),root))
    buf=zlib.compress(json.dumps(out,separators=(',',':')).encode(),2)
    return counts,visited,buf

def unpack(buf):
    for tag,seed,kind,x,r,m,d,h,b,root in json.loads(zlib.decompress(buf)):
        yield tag,seed,kind,Problem(tuple(x),tuple(r),m),d,h,bytes.fromhex(b),root

def run(cfg):
    torch.set_num_threads(1)
    if shutil.disk_usage(cfg.out.parent).free<1<<30:raise OSError('space')
    net=Policy(cfg.model)
    if not isinstance(net.decoder,Empty):raise ValueError('needs scratch model')
    db=sqlite3.connect(cfg.out)
    db.executescript('''
    create table if not exists settings(code text,config text);
    create table if not exists visits(fold text,lo int,src text,stats text,cpu real,wall real,
        seen blob,tag text,data blob,primary key(fold,lo));
    create table if not exists splits(fold text primary key,src text,tasks int);
    ''')
    args={k:v for k,v in vars(cfg).items() if k not in ('model','source','out','until')}
    setup=version(),json.dumps(dict(args,proposer=sha(cfg.model)),sort_keys=True)
    if not db.execute('select * from settings').fetchall():
        with db:db.execute('insert into settings values(?,?)',setup)
    if db.execute('select * from settings').fetchall()!=[setup]:raise ValueError('setup')
    done=set();seen=set();parents={};new=0
    for fold in ('dev','fit','mixed'):
        requested=getattr(cfg,fold)
        data=list(batches(cfg.source,cfg.stop,fold,requested))
        if len(data)!=requested:raise ValueError('sample size')
        manifest=[];total=Counter()
        for lo in range(0,len(data),cfg.batch):
            group=data[lo:lo+cfg.batch]
            for tag,seed,kind,_ in group:
                if tag in seen or parents.setdefault(seed,fold)!=fold or ((kind in ('mix','blend'))!=(fold=='mixed')):
                    raise ValueError('overlap')
                seen.add(tag)
            src=digest(repr(group).encode())
            old=db.execute('select src,stats,cpu,wall,seen,tag,data from visits where fold=? and lo=?',(fold,lo)).fetchone()
            if old:
                source,stats,cpu,wall,keys,k,b=old
                if source!=src or digest(b)!=k:raise ValueError('mismatch')
                live=json.loads(zlib.decompress(keys))
                if done.intersection(live):raise ValueError('cached overlap')
                done.update(live)
                stats=json.loads(stats)
            else:
                if cfg.until and new>=cfg.until:return
                t=time.process_time();w=time.monotonic()
                stats,live,b=trace(group,net,cfg,done)
                cpu=time.process_time()-t;wall=time.monotonic()-w
                keys=zlib.compress(json.dumps(live).encode(),1)
                k=digest(b)
                with db:db.execute('insert into visits values(?,?,?,?,?,?,?,?,?)',
                    (fold,lo,src,json.dumps(stats,sort_keys=True),cpu,wall,keys,k,b))
                new+=1
                if lo%(4*cfg.batch)==0:print(fold,lo,stats['states'],round(cpu,2),round(wall,2),flush=True)
            manifest.append((src,k))
            total.update(stats);total.update(cpu=cpu,wall=wall)
        m=digest(repr(manifest).encode())
        with db:db.execute('insert or ignore into splits values(?,?,?)',(fold,m,len(data)))
        if db.execute('select src,tasks from splits where fold=?',(fold,)).fetchone()!=(m,len(data)):raise ValueError('split')
        print('summary',fold,m,dict(total),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','model','out'):p.add_argument(k,type=Path)
    for k,v in dict(stop=1190,batch=96,dev=768,fit=12288,mixed=1536,limit=7,beam=4,
                    branches=7,three=6,arity=12,until=0).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
