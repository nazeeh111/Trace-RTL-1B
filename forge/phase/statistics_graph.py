"""Continuous area and timing descriptors with a signal-by-channel attribution."""
from virtual import coverage,describe,Graph,ROOT,sha,LIB_HASH,np
from ledger import setup
from pathlib import Path
from collections import Counter
import sys,zlib,time,sqlite3,json,resource,argparse
sys.path.append(str(ROOT/'choice'))
from unify import typed_prices

def signature():
    material=[Path(__file__),Path(__file__).with_name('virtual.py'),Path(__file__).with_name('cover.cpp'),
              ROOT/'credit/representation.py',ROOT/'choice/unify.py']
    return sha(b''.join(p.read_bytes() for p in material)+LIB_HASH.encode())

def atoms(g):
    # Separate raw area hypotheses from the learned weights. Every row
    # is attached to one signal. Channel sums reproduce the descriptor.
    signals,_,critical,active=describe(g)
    cost=np.asarray(typed_prices(g),np.float32)
    terms=signals[:,12]
    fan=np.c_[signals[:,14],signals[:,15],signals[:,16]]
    typed=cost[:,None]*signals[:,:5]
    junctions=terms[:,None]*fan*.715
    activity=signals[active>0]
    if not len(activity) or not cost.sum()>0:raise ValueError('empty graph')
    n,d=g.score()
    parts=[typed,junctions]
    desc=[np.log1p([n,d,g.n,len(g.out)]),activity.mean(0),activity.std(0),
          (signals*critical[:,None]).sum(0)/max(critical.sum(),1.)]
    for alpha in (.05,.50):
        obs,_=coverage(g,penalty=alpha)
        value=obs[:,:,0]
        distinct=(value[:,:,None]*obs[:,:,8:14]).sum(1)
        if not np.isclose(value.sum(),distinct.sum(),rtol=1.e-5,atol=1.e-4):
            raise ArithmeticError('unassigned cover type')
        live=obs[obs[:,:,1]>0]
        if not len(live):raise ValueError('no cover')
        parts.extend([distinct,value])
        desc.extend([live.mean(0),live.std(0),live.max(0)])
    # One mean prior from two structural and four cover channels.
    weights=np.concatenate(parts,1).astype(np.float32)/6.
    areas=weights.sum(0)
    if len(areas)!=24 or not .01<areas.sum()<1.e7:raise ArithmeticError('channels')
    base=max(1.,float(areas.sum()))
    desc.append(areas/base)
    x=np.concatenate(desc).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(weights).all():raise ValueError('nonfinite graph')
    return weights,x

def setup_cache(path,version):
    out=sqlite3.connect(path,timeout=60)
    out.executescript("""
    pragma journal_mode=WAL;
    create table if not exists config(version text);
    create table if not exists graphs(id text primary key,seed int,kind text,fold text,area real,delay real,
                                      features blob,channels blob,nodes int,depth int);
    create table if not exists costs(last_key text primary key,cpu real,wall real,attempts int);
    """)
    old=out.execute('select version from config').fetchone()
    if old:
        if old!=(version,):raise ValueError('changed features')
    else:
        with out:out.execute('insert into config values(?)',(version,))
    return out

def run(args):
    with sqlite3.connect(f'file:{args.ledger}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(setup(),):raise ValueError('stale ledger')
        if db.execute('select max(seed) from roots').fetchone()[0]<args.stop-1:raise ValueError('incomplete ledger')
        rows=db.execute("""select seed,kind,split,id,n,m,a,s,bits from graphs join roots using(seed)
                       where seed<? and s is not null and a>0 order by seed,id""",(args.stop,)).fetchall()
    version=signature()
    out=setup_cache(args.output,version)
    seen={k for k, in out.execute('select id from graphs')}
    rows=[r for r in rows if r[3] not in seen]
    print('prepare',version,len(rows),len(seen),flush=True)
    start=time.process_time();tic=time.monotonic()
    missing=Counter()
    for i in range(0,len(rows),96):
        v=rows[i:i+96]
        part=[]
        t=time.process_time();w=time.monotonic()
        for seed,kind,split,key,n,m,a,s,body in v:
            fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
            if (kind in ('blend','mix'))!=(fold=='mixed'):raise ValueError('wrong family')
            raw=zlib.decompress(body)
            if sha(raw)!=key:raise ArithmeticError('network integrity')
            g=Graph.load(raw,n,m)
            if g.score()[0]<=0:
                missing['constant']+=1
                continue
            wgt,x=atoms(g)
            part.append((key,seed,kind,fold,a,2.-s,x.tobytes(),wgt.sum(0).tobytes(),*g.score()))
        with out:
            out.executemany('insert into graphs values(?,?,?,?,?,?,?,?,?,?)',part)
            if part:
                out.execute('insert into costs values(?,?,?,?)',
                            (part[-1][0],time.process_time()-t,time.monotonic()-w,len(v)))
        if i%480==0 or i+len(v)==len(rows):
            print('graphs',i+len(v),missing,'cpu',round(time.process_time()-start,3),
                  'wall',round(time.monotonic()-tic,3),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    out.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ledger',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--stop',type=int,default=1200)
    run(p.parse_args())
