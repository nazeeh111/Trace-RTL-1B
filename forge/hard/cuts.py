"""Mine bounded functional specifications from source processor logic only.

Graph construction and assignment to train/dev/mixed precede any completion
search. Duplicate signed truth columns and one-instruction targets are removed.
This database holds task specifications. It contains no search outputs.
"""
from pathlib import Path
import sys,sqlite3,json,zlib,time,resource,argparse,struct
from types import SimpleNamespace
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
for k in ('choice','recover','credit','agent','pairs'):sys.path.append(str(ROOT/k))
from derive import queries
from build import Task,State,complete,verify,key
from ledger import setup,sha,Graph
import torch

def identify(task):
    # The variable order inside a truth column is fixed by the independent
    # cut leaves. Secondary divisors can be arbitrarily ordered or inverted.
    raw=task.care,key(task.target,task.care),tuple(sorted(key(v,task.care) for v in task.leaves))
    return sha(repr(raw).encode())

def scan(g,budget):
    choices=defaultdict(dict);cfg={}
    for k,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        cfg[k]=(a,b,0)
        choices[k][cfg[k]]=(1.,1.,1)
    pool=SimpleNamespace(n=g.n,out=g.out,candidates=choices,level=g.level)
    for task,examples in queries(pool,cfg,budget,learned=False,masked=True):
        if task.budget<2 or len(task.leaves)<3:continue
        sol=complete(State(0,task.leaves,(),0.),task)
        if sol is not None:
            if not verify(task,sol):raise ArithmeticError('trivial program mismatch')
            continue
        yield task,len(examples),int(examples[0].guard!=1)

def encode(task):
    return json.dumps([task.leaves,task.target,task.care,task.budget],separators=(',',':'))
def decode_task(s):
    x,y,m,b=json.loads(s)
    return Task(tuple(x),y,m,b)

def run(args):
    torch.set_num_threads(1)
    out=sqlite3.connect(args.out)
    out.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS version(code text);
    CREATE TABLE IF NOT EXISTS done(id text primary key,cpu real,wall real,qty int);
    CREATE TABLE IF NOT EXISTS tasks(id text primary key,seed int,kind text,split text,problem text,guarded integer);
    CREATE TABLE IF NOT EXISTS occurrence(id text,parent text,n integer,primary key(id,parent));
    """)
    stamp=sha(setup().encode()+str(args.budget).encode()+Path(__file__).read_bytes()+
              (ROOT/'choice/derive.py').read_bytes()+(ROOT/'recover/build.py').read_bytes())
    old=out.execute('select code from version').fetchone()
    if old and old!=(stamp,):raise ValueError('checkpoint mismatch')
    if not old:out.execute('insert into version values(?)',(stamp,))
    out.commit()
    with sqlite3.connect(f'file:{args.input}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(setup(),):raise ValueError('graph configuration')
        if db.execute('select max(seed) from roots').fetchone()[0]<args.stop-1:raise ValueError('snapshot')
        rows=db.execute("""select graphs.id,seed,kind,split,n,m,bits from graphs join roots using(seed)
                    where seed<? order by seed,id""",(args.stop,)).fetchall()
    seen={x for x, in out.execute('select id from done')}
    t=time.process_time();w=time.monotonic()
    print('graphs',len(rows),'resume',len(seen),flush=True)
    for i,(k,seed,kind,split,n,m,blob) in enumerate(rows):
        if k in seen:continue
        a=time.process_time();b=time.monotonic()
        g=Graph.load(zlib.decompress(blob),n,m)
        tasks=list(scan(g,args.budget))
        fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
        hits=Counter()
        with out:
            for task,count,masked in tasks:
                digest=identify(task)
                out.execute('insert or ignore into tasks values(?,?,?,?,?,?)',
                            (digest,seed,kind,fold,encode(task),masked))
                hits[digest]+=count
            out.executemany('insert into occurrence values(?,?,?)',[(d,k,c) for d,c in hits.items()])
            out.execute('insert into done values(?,?,?,?)',(k,time.process_time()-a,time.monotonic()-b,len(tasks)))
        if i%100==0 or i+1==len(rows):
            print(i+1,'unique',out.execute('select split,count(*),sum(guarded) from tasks group by split').fetchall(),
                  'cpu',round(time.process_time()-t,3),'wall',round(time.monotonic()-w,3),
                  'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    out.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stop',type=int,default=600)
    p.add_argument('--budget',type=int,default=96)
    run(p.parse_args())
