"""Compare definitions of a proved Boolean function in different DAGs.

The target of one comparison is the difference of mapped costs that reach
the same function in two implementations. This is an amortized quantity,
not an estimate of the exact cost of a splice. No cell map is used as input.
"""
from pathlib import Path
import sys,itertools,math,time,hashlib,zlib,sqlite3,json,argparse,resource
from collections import defaultdict,Counter
from virtual import coverage,ROOT,LIB_HASH,sha,Graph,np
for d in ('choice','credit','engine'):
    if str(ROOT/d) not in sys.path:sys.path.append(str(ROOT/d))
from unify import Arena,typed_prices
from representation import describe
from ledger import setup
from collect import cpu

def signature():
    files=[ROOT/rel for rel in ['phase/frontier.py','phase/cover.cpp','phase/virtual.py',
                                'choice/unify.py','credit/representation.py']]
    return sha(setup().encode()+b''.join(f.read_bytes() for f in files))

def carry(g,x,weight):
    """Charge each occurrence of a fanin a fraction of its total cost."""
    y=np.array(x,copy=True,dtype=np.float64,order='C')
    # A backwards query is a forward topological sum. Shared transitive
    # fanins are counted once across all outputs (including aliases).
    for j in range(g.n+1,len(g.gates)):
        u,v=g.gates[j]
        a,b=u>>1,v>>1
        y[j]+=y[a]*weight[a]+y[b]*weight[b]
    return y

def profile(g,truth=None):
    x,_,crit,active=describe(g)
    cells,_=coverage(g)
    signed=cells.reshape(len(x),-1)
    typed=np.array(typed_prices(g))
    virtual=cells[:,:,0].sum(1)
    weights=x[:,26].astype(np.float64)
    outputs=np.asarray(g.out)>>1
    # A forward recurrence over the DAG gives exact histograms in two
    # receptive fields: the entire cone and an exponentially fading one.
    atoms=np.column_stack([x[:,:6],x[:,12],x[:,14:21],x[:,39],x[:,41],
                           virtual,typed,cells[:,:,1].sum(1),cells[:,:,2].min(1)])
    deep=carry(g,atoms,weights)
    near=carry(g,atoms,.49*weights)
    scale=np.maximum(1.,deep[:,:6].sum(1,keepdims=True))
    raw=np.column_stack([x,signed,near/3.,deep/scale,np.log1p(deep)/3.])
    # Discount neither a compared root nor an output. The root can be
    # reused in a completely different set of fanouts after extraction.
    refs=deep[:,[6,17,16]]
    data=np.array(raw,dtype=np.float32,order='C')
    if truth is None:return data,refs
    label=carry(g,truth,weights)
    check=(label[outputs]*weights[outputs]).sum()
    if abs(check-truth.sum())>1.e-4*max(1.,check):
        raise ValueError('flow conservation failed')
    return data,refs,label

def alternatives(g,table):
    for j in range(g.n+1,len(g.gates)):
        a,b=g.gates[j]
        x,y=table[a>>1]^(a&1),table[b>>1]^(b&1)
        t=table[j]
        if t>>1<=g.n or t>>1 in (x>>1,y>>1) or x>>1==y>>1 or min(x,y)<2:continue
        yield t>>1,(min(x,y),max(x,y),t&1),j

def compare(rows):
    pool=Arena(rows[0][0].n)
    classes=defaultdict(list)
    features=[];measure=[]
    try:
        for i,(g,y,total) in enumerate(rows):
            pool.insert(g,str(i))
            f,r,t=profile(g,y)
            for k,key,j in alternatives(g,pool.models[-1]):
                idx=len(features)
                features.append(f[j])
                measure.append((*r[j],t[j],total))
                classes[k].append((i,key,idx))
        # One sample per pair of distinct derivations. Avoid the Cartesian
        # product of repeated aliases within an implementation.
        tests=[];seen=set()
        for k,choices in classes.items():
            for (i,a,x),(j,b,y) in itertools.combinations(choices,2):
                if i==j or a==b or (k,i,j,a,b) in seen:continue
                seen.add((k,i,j,a,b))
                tests.append((x,y))
        nterms=len(tests)
        if not nterms:return b'',b'',b'',0,0,pool.report()
        used,ids=np.unique(np.array(tests,dtype=np.int32).flatten(),return_inverse=True)
        data=np.asarray(features,dtype=np.float32)[used]
        metric=np.asarray(measure,dtype=np.float32)[used]
        compress=lambda b:zlib.compress(b,2)
        return compress(data.tobytes()),compress(metric.tobytes()),compress(ids.astype(np.int32).tobytes()),len(data),nterms,pool.report()
    finally:pool.close()

def open_cache(path):
    db=sqlite3.connect(path)
    db.executescript('''
        create table if not exists header(code text);
        create table if not exists parts(seed integer primary key,fold text,kind text,digest text,
            signals int,decisions int,x blob,y blob,p blob,report text,cpu real);
    ''')
    head=signature()
    if db.execute('select count(*) from header').fetchone()==(0,):
        db.execute('insert into header values (?)',(head,))
        db.commit()
    if db.execute('select code from header').fetchall()!=[(head,)]:raise ValueError('kernel mismatch')
    return db

def collect(args):
    import torch
    torch.set_num_threads(1)
    t=cpu();w=time.monotonic()
    db=open_cache(args.out)
    with sqlite3.connect(f'file:{args.ledger}?mode=ro',uri=True) as src:
        if src.execute('select code from info').fetchone()!=(setup(),):raise ValueError('source')
        parents=src.execute('select seed,kind,split from roots where seed<? order by seed',(args.stop,)).fetchall()
        from synthetic import Task
        expected=[];known=set()
        for i in range(args.stop):
            task=Task(i)
            root=task.family_id()
            if root not in known:expected.append((i,task.kind,task.split))
            known.add(root)
        if parents!=expected:raise ValueError('incomplete deduplicated parent snapshot')
        for seed,kind,split in parents:
            fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
            rows=[];h=hashlib.sha256()
            start=cpu()
            for key,n,m,a,slack,bits,cost in src.execute('select id,n,m,a,s,bits,credit from graphs where seed=? order by id',(seed,)):
                if a<=0 or slack is None or slack>=2:continue
                raw=zlib.decompress(bits)
                if sha(raw)!=key:raise ValueError('graph digest')
                y=np.frombuffer(zlib.decompress(cost),dtype=np.float32)
                if not np.isclose(y.sum(),a):raise ValueError('incomplete cost')
                graph=Graph.load(raw,n,m)
                if not graph.score()[0]:continue
                h.update((key+str(a)).encode());h.update(y)
                rows.append((graph,y,a))
            previous=db.execute('select digest,kind,fold from parts where seed=?',(seed,)).fetchone()
            if previous:
                if previous!=(h.hexdigest(),kind,fold):raise ValueError('cache mismatch')
                continue
            data,metric,choices,n,m,r=compare(rows) if len(rows)>1 else (b'',b'',b'',0,0,{})
            db.execute('insert into parts values(?,?,?,?,?,?,?,?,?,?,?)',
                         (seed,fold,kind,h.hexdigest(),n,m,data,metric,choices,json.dumps(r),round(cpu()-start,6)))
            db.commit()
            if seed%25==24 or seed==args.stop-1:
                print(seed+1,db.execute('select fold,sum(signals),sum(decisions) from parts group by fold').fetchall(),
                    'cpu',round(cpu()-t,3),'wall',round(time.monotonic()-w,3),
                    'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ledger',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stop',default=600,type=int)
    collect(p.parse_args())

