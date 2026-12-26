"""Derive competing, fully specified cell programs from the synthetic corpus.

Only original (v=0) mapped graphs enter. No variant from a different
partition can supply a training transition. The historical family split
is fixed before emission, with an additional conservative shape screen.
"""
from actions import Network,examples,INV,LIB_HASH,cpu,np,sys,HERE,itertools,check,digest
from cost import Schedule
import hashlib,json,sqlite3,zlib,io,argparse,time,resource,collections
from pathlib import Path

def shape(net):
    p,outputs,rows=net
    graph={z:(gate,pins) for gate,*pins,z in rows}
    cache={x:b'i' for x in p};cache.update({'0':b'0','1':b'1'})
    def rec(v):
        if v not in cache:
            tag,inputs=graph[v]
            # Drop source names, pin order and the distinction between
            # repeated and distinct occurrences of a primary input.
            cache[v]=hashlib.sha256(tag.encode()+b'('+b''.join(sorted(map(rec,inputs)))+b')').digest()
        return cache[v]
    return hashlib.sha256(b''.join(sorted(map(rec,outputs)))).hexdigest()

def partition(records):
    seen=set();roots=set()
    for key,kind,root,net in records:
        fold={'blend':'validation','mix':'transfer'}.get(kind,'train')
        sig=shape(net)
        if root in roots or sig in seen:fold='duplicate'
        roots.add(root);seen.add(sig)
        yield key[0],root,sig,fold,kind,net

def contract(a):
    names=['actions.py','lessons.py','cost.py','reprice.cpp']
    return dict(algorithm={name:digest(HERE/name) for name in names},source='labels-v0',
                library=LIB_HASH,seed=a.seed,max_seed=a.stop,walks=a.walks,cap=40,width=4)

def persist(p,conf):
    db=sqlite3.connect(p,timeout=60)
    db.executescript('''create table if not exists config(id integer primary key, value text);
    create table if not exists derived(seed integer primary key,root text,structure text,fold text,kind text,
          measures text,seconds real,example blob);''')
    db.execute('insert or ignore into config values(0,?)',(json.dumps(conf),))
    check(json.loads(db.execute('select value from config where id=0').fetchone()[0])==conf,'configuration conflict')
    db.commit()
    return db

def arrays(**kw):
    s=io.BytesIO()
    np.savez(s,**kw)
    return zlib.compress(s.getvalue(),2)

def decode(data):
    with np.load(io.BytesIO(zlib.decompress(data)),allow_pickle=False) as vals:
        return {k:vals[k] for k in vals.files}

def distill(net,seed,walks):
    a=Network(net)
    s=Schedule(a)
    local,greedy=s.descend(s.seed)
    best,stats=s.teacher(seed,walks=walks)
    check(local==stats['descend'],'descent')
    splits=collections.Counter()
    base,_,_,refs=s.update(greedy)
    target,_,_,fin=s.update(best)
    check(base>=target,'teacher regressed')
    for i in range(1,a.n):
        was=sum(refs[i*2:i*2+2])>0
        now=sum(fin[i*2:i*2+2])>0
        if was and not now:splits['deleted']+=1
        if now and (not was or greedy[i]!=best[i]):splits['new']+=1
        if now and was and greedy[i]==best[i]:splits['unchanged']+=1
    stats.update(splits,n=a.n,m=a.count)
    payload=arrays(seed=s.seed,greedy=greedy,goal=best,offset=s.offset,ops=s.ops,out=s.out,
                   gate=np.array([m.gate for ops in a.choices for m in ops],dtype='S16'))
    return payload,stats

def run(args):
    t0=time.monotonic();t=cpu()
    db=persist(args.output,contract(args))
    cached={seed:(root,sig,fold,kind) for seed,root,sig,fold,kind in db.execute('select seed,root,structure,fold,kind from derived')}
    folds=collections.Counter()
    totals=collections.defaultdict(collections.Counter)
    records=itertools.chain(*(examples(args.corpus,g,args.stop) for g in ['train','validation']))
    for j,(seed,root,sig,fold,kind,net) in enumerate(partition(records)):
        if seed in cached:
            check(cached[seed]==(root,sig,fold,kind),'root changed')
            stats=json.loads(db.execute('select measures from derived where seed=?',(seed,)).fetchone()[0])
        else:
            start=cpu()
            data,stats=(None,{}) if fold=='duplicate' else distill(net,args.seed+seed,args.walks)
            db.execute('insert into derived values(?,?,?,?,?,?,?,?)',
                       (seed,root,sig,fold,kind,json.dumps(stats),cpu()-start,data))
            db.commit()
        folds[fold]+=1
        totals[fold].update(stats)
        if j<4 or (j+1)%32==0:print('records',j+1,folds,round(cpu()-t,3),round(time.monotonic()-t0,3),flush=True)
    db.close()
    print(json.dumps(dict(groups=folds,totals=totals,peak_kib=resource.getrusage(0).ru_maxrss,
                          cpu=cpu()-t,wall=time.monotonic()-t0,gpu_seconds=0),sort_keys=True))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=16384)
    p.add_argument('--stop',type=int,default=1200);p.add_argument('--walks',type=int,default=64)
    run(p.parse_args())
