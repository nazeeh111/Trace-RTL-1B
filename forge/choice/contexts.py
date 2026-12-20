"""Build signed SAT-aligned alternatives for label-free extraction training.

Keep the original split. The only inputs from the implementation ledger
are the AIGs and their provenance. Area and slack measurements are hidden.
"""
from unify import Arena,ROOT,Graph
from extract import flow,realize,available
from demand import pack
import sys
for name in ('phase','pairs','relation','choice','lift'):
    sys.path.append(str(ROOT/name))
sys.path.append(str(ROOT))
from charge import Score,sha,signature,torch
from ledger import setup
from collections import Counter
from pathlib import Path
import numpy as np
import json,time,resource,argparse,sqlite3,zlib,shutil

def version():
    return sha(b''.join((Path(__file__).with_name(k)).read_bytes() for k in
        ('contexts.py','unify.py','demand.py','extract.py'))+signature().encode()+setup().encode())

def state(pool,initial,price):
    nodes,ops,arrays=pack(pool,initial,price,True)
    start,pair,roots,cost,pick=arrays
    data=[]
    for i,j in enumerate(nodes):
        for u in range(start[i],start[i+1]):
            a,b,phase=ops[u]
            x,y,count,sources,_=pool.candidates[j][ops[u]]
            data.append((x/count,y/count,count,len(sources),a&1,b&1,phase))
    if len(data)!=len(ops):raise ArithmeticError('index')
    return nodes,ops,(*arrays,np.array(data,np.float64).reshape(-1,7))

def unpack(buf):
    start,pair,roots,price,pick,info=json.loads(zlib.decompress(buf))
    arrays=tuple(np.array(v,t) for v,t in zip([start,pair,roots,price,pick,info],
         [np.int32,np.int32,np.int32,np.float64,np.int32,np.float64],strict=True))
    return arrays

def assemble(graphs,model):
    pool=Arena(graphs[0].n)
    try:
        metrics=model.batch(graphs)
        for i,(g,(_,_,charges)) in enumerate(zip(graphs,metrics,strict=True)):
            pool.insert(g,str(i),charges)
        return pool
    except BaseException:
        pool.close();raise

def collect(graphs,model):
    pool=assemble(graphs,model)
    try:
        stats=Counter(graphs=len(graphs),sat=pool.stats['sat'],excluded=pool.stats['excluded_outputs'])
        if not available(pool):return b'',stats
        chosen=flow(pool,.7,rounds=4,penalty=.14)
        nodes,ops,arrays=state(pool,chosen,.7)
        start,children,roots,cost,pick,info=arrays
        g,bad=realize(pool,chosen)
        if bad or not np.isfinite(cost).all() or not (cost>0).all():raise ArithmeticError('unpriced graph')
        stats.update(nodes=len(nodes),alternatives=len(ops),outputs=int(roots.sum()),
                     flexible=int((np.diff(start)>1).sum()),decisions=len(chosen),height=g.score()[1])
        if not stats['flexible']:return b'',stats
        return zlib.compress(json.dumps([x.tolist() for x in arrays],
                        separators=(',',':'),allow_nan=False).encode(),2),stats
    finally:pool.close()

def members(db,seed):
    rows=db.execute('select id,n,m,bits from graphs where seed=? order by id',(seed,)).fetchall()
    graphs=[]
    for tag,n,m,b in rows:
        raw=zlib.decompress(b)
        if sha(raw)!=tag:raise ValueError('graph digest')
        g=Graph.load(raw,n,m)
        if g.score()[0]:graphs.append(g)
    return graphs,sha(repr([(t,n,m) for t,n,m,_ in rows]).encode())

def run(args):
    torch.set_num_threads(1)
    if shutil.disk_usage(args.out.parent).free<1<<30:raise OSError('scratch capacity')
    model=Score(args.prices)
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as src:
        if src.execute('select code from info').fetchone()!=(setup(),):raise ValueError('ledger')
        roots=src.execute('select seed,kind,split,digest from roots where seed<? order by seed',(args.stop,)).fetchall()
        if not roots or roots[-1][0]!=args.stop-1 or len({v[-1] for v in roots})!=len(roots):
            raise ValueError('incomplete or duplicate groups')
        db=sqlite3.connect(args.out)
        db.executescript('''
        create table if not exists meta(code text,source text,model text,stop int);
        create table if not exists items(seed int primary key,fold text,kind text,src text,
               k text,data blob,stats text,cpu real,wall real);
        ''')
        settings=version(),sha(repr(roots).encode()),sha(args.prices.read_bytes()),args.stop
        if not db.execute('select * from meta').fetchall():
            with db:db.execute('insert into meta values(?,?,?,?)',settings)
        if db.execute('select * from meta').fetchall()!=[settings]:raise ValueError('settings')
        counts={};added=0
        for i,(seed,kind,split,digest) in enumerate(roots):
            fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
            if (kind in ('mix','blend'))!=(fold=='mixed'):raise ValueError('split')
            old=db.execute('select src,k,data,stats,cpu,wall from items where seed=?',(seed,)).fetchone()
            t=time.process_time();w=time.monotonic()
            graphs,key=members(src,seed)
            if old:
                previous,tag,b,summary,cpu,wall=old
                if key!=previous or tag!=sha(b):raise ValueError('changed corpus')
                stat=json.loads(summary)
            else:
                if len(graphs)<2:b,stat=b'',Counter(graphs=len(graphs))
                else:b,stat=collect(graphs,model)
                stat.update(roots=1,usable=int(bool(b)))
                cpu=time.process_time()-t;wall=time.monotonic()-w
                with db:db.execute('insert into items values(?,?,?,?,?,?,?,?,?)',
                    (seed,fold,kind,key,sha(b),b,json.dumps(stat,sort_keys=True),cpu,wall))
                added+=1
            total=counts.setdefault(fold,Counter())
            total.update(stat);total.update(cpu=cpu,wall=wall)
            if i%40==0:print(i,seed,fold,total['usable'],total['flexible'],round(total['cpu'],2),flush=True)
            if args.until and added>=args.until:return
        print('complete',counts,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        db.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','prices','out'):p.add_argument(k,type=Path)
    p.add_argument('--stop',type=int,default=1200)
    p.add_argument('--until',type=int)
    run(p.parse_args())
