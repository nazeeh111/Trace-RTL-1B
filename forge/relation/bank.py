"""Compact training buffer for a graph-conditioned gate generator.

Keep one source graph per parent and split before collecting decisions.
All context variables are computed from the problems alone. Labels are
live gates of known feasible programs, never graph identifiers.
"""
import time,sqlite3,json,zlib,argparse,hashlib,random,resource
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from prior import address,version,encode,load_model,profile
from corpus import read,identity,version as corpus_version
from specification import Solution,step,close

def stamp():
    return hashlib.sha256(Path(__file__).read_bytes()+version().encode()+corpus_version().encode()).hexdigest()

def labels(p,answer,tag):
    live=p.inputs
    n=len(live)
    last=len(answer.gates)-1
    if last<1:return
    # The first decision and a deterministic later decision. Remove
    # dead columns after their final use in the teacher program.
    chosen={0}
    if last>=2:chosen.add(1+int(tag,16)%(last-1))
    use=tuple(range(n))
    for t,(i,j,k) in enumerate(answer.gates):
        if t>max(chosen):break
        if t in chosen:
            x=tuple(live[u] for u in use)
            if len(x)<2 or close(x,p) is not None:return
            index={u:a for a,u in enumerate(use)}
            z=[]
            for a,b,op in answer.gates[t:]:
                if b not in index or a not in index:continue
                u,v=index[a],index[b]
                z.append(((u*len(x)+v)*5+op))
            if not z:raise ArithmeticError('teacher frontier')
            yield x,p,tuple(z)
        live=live+(step(i,j,k,live,p.mask),)
        needed={u>>1 for u in answer.roots if u>=0}
        for a,b,_ in answer.gates[t+1:]:needed.update((a,b))
        use=tuple(s for s in range(len(live)) if s in needed)

def roots(path,stop):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        if db.execute('select code from meta').fetchone()!=(corpus_version(),):raise ValueError('source code')
        if db.execute('select max(seed) from seen').fetchone()[0]<stop:raise ValueError('pending extraction')
        rows=db.execute('select seed,fold,kind,source,id,body from examples where seed<? order by seed,id',(stop,)).fetchall()
    choices=defaultdict(lambda:defaultdict(list))
    for seed,fold,kind,source,tag,body in rows:
        if (kind in ('mix','blend'))!=(fold=='mixed'):raise ArithmeticError('family split')
        choices[seed,fold,kind][source].append((tag,body))
    for (seed,fold,kind),groups in choices.items():
        source=min(groups,key=lambda k:(-len(groups[k]),k))
        yield seed,fold,kind,source,groups[source]

def fold_batch(batch,base):
    x=encode([(v,p) for v,p,_ in batch],base)
    if not np.isfinite(x).all():raise ArithmeticError('feature stability')
    y=np.zeros(x.shape[:2],np.uint8)
    ix={v:j for j,v in enumerate(address(len(batch[0][0])))}
    for j,(_,p,z) in enumerate(batch):
        y[j,[ix[u] for u in z]]=1
    if not np.all(y.sum(1)>0):raise ArithmeticError('empty supervision')
    return x.astype(np.float16),y

def compress(obs,y):
    if len(obs)!=len(y) or obs.shape[1]!=53:raise ValueError('storage')
    return zlib.compress(obs.tobytes()+y.tobytes(),1)
def unpack(raw):
    data=zlib.decompress(raw)
    if len(data)%107:raise ValueError('record length')
    n=len(data)//107
    return np.frombuffer(data,np.float16,53*n).reshape(n,53),np.frombuffer(data,np.uint8,n,106*n)

def run(args):
    torch.set_num_threads(1)
    base=load_model(args.base)
    db=sqlite3.connect(args.out,timeout=45)
    db.executescript("""
    pragma journal_mode=WAL;
    create table if not exists meta(version text, base text, samples int);
    create table if not exists houses(seed integer primary key,fold text,kind text,source text,context blob,n int,signature text);
    create table if not exists rows(id integer primary key,seed int,n int,actions int,data blob);
    create index if not exists parent on rows(seed);
    create table if not exists progress(seed int,cpu real,wall real,n int);
    """)
    config=stamp(),hashlib.sha256(args.base.read_bytes()).hexdigest(),args.samples
    old=db.execute('select version,base,samples from meta').fetchone()
    if old and old!=config:raise ValueError('configuration')
    if not old:
        with db:db.execute('insert into meta values(?,?,?)',config)
    done={seed for seed, in db.execute('select seed from houses')}
    print('cache',config,'seen',len(done),flush=True)
    started=time.process_time();wall=time.monotonic()
    counts=Counter();pending=[]
    def save(group):
        t=time.process_time();w=time.monotonic()
        buckets=defaultdict(list)
        houses=[]
        for seed,fold,kind,source,samples in group:
            ps=[]
            h=hashlib.sha256()
            for key,body in samples[:args.samples]:
                p,a=read(body)
                if identity(p)!=key:raise ArithmeticError('stale row')
                ps.append(p)
                h.update(body.encode())
                for x,p,z in labels(p,a,key):
                    buckets[len(x)].append((seed,(x,p,z)))
                    counts[fold+'_states']+=1
            context=profile(ps)
            houses.append((seed,fold,kind,source,context.tobytes(),len(ps),h.hexdigest()))
            counts[fold]+=1
        packed=defaultdict(list)
        for n,rows in sorted(buckets.items()):
            for i in range(0,len(rows),96):
                seeds,part=zip(*rows[i:i+96])
                a,b=fold_batch(part,base)
                for seed,x,y in zip(seeds,a,b):
                    packed[seed,n].append((x,y))
        with db:
            db.executemany('insert into houses values (?,?,?,?,?,?,?)',houses)
            for (seed,n),values in sorted(packed.items()):
                x,y=[np.concatenate(v) for v in zip(*values)]
                db.execute('insert into rows(seed,n,actions,data) values(?,?,?,?)',(seed,n,len(values),compress(x,y)))
            db.execute('insert into progress values(?,?,?,?)',(houses[-1][0],time.process_time()-t,time.monotonic()-w,len(group)))
        print(houses[-1][0],dict(counts),'cpu',round(time.process_time()-started,3),
              'wall',round(time.monotonic()-wall,3),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    for row in roots(args.source,args.stop):
        if row[0] in done:continue
        pending.append(row)
        if len(pending)>=16:
            save(pending)
            pending=[]
    if pending:save(pending)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['source','base','out']:p.add_argument(k,type=Path)
    p.add_argument('--samples',type=int,default=72)
    p.add_argument('--stop',type=int,default=200)
    run(p.parse_args())
