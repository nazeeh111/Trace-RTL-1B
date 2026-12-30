"""Generate inverse circuit edits under a double holdout.

Partition parent graph families and function orbits before generating an
edit. The learner can see only rows on both training axes. No new target
matches any training or reserved processor-slice operation (even after
the specified permutations). Baseline labels come from training-only
programs. Measure cross-family generalization on other parents and other
truth tables. The external processor evaluation is entirely separate.
"""
from intervention import (Path,require,np,Counter,defaultdict,domains,master,Effects,holes,taps,
            gen,pack,unpack,cpu,boot,json,raw,digest,sha,represent,pair,reverse_state,
            argparse,resource,lru_cache,ALL,FIXED)
import intervention
from curriculum import save
import sqlite3,zlib


def code():return sha(Path(__file__).read_bytes()+intervention.code().encode())


@lru_cache(None)
def decoder():
    m=np.full(65536,-1,np.int32)
    for v in range(len(m)):
        p=represent(*pair(v))
        if p is not None:m[v]=p[0]+256*p[1]
    return m


def assign(x):
    i=int(sha(raw(x)),16)%10
    return 2 if i==0 else 1 if i==1 else 0


def skeleton(key):
    """Erase programming symbols, phases and the two operand names."""
    r=unpack(key)
    tokens=[('gnd',),('input',),('input',),('state',)]+[('pin',)]*r.pins
    for op,a,b,c in r.gates:
        t=[tokens[a//2],tokens[b//2]]
        if op==2:t.append(tokens[c//2])
        else:t.sort(key=raw)
        tokens.append(('gate',op,*t))
    return sha(raw([tokens[x//2] for x in r.roots]))


def folds(known):
    banned={domains.orbit(tuple(v)) for v in known}
    ft=np.full(65536,-1,np.int8)
    for h in map(int,np.unique(decoder())):
        if h<0:continue
        q=domains.orbit(pair(h))
        if q in banned:continue
        # Same assignment as the function curriculum, with its excluded
        # operations removed completely on all three requested splits.
        r=int(sha(raw(['operations.20261230',*q])),16)%10
        ft[h]=2 if r in (0,1) else 1 if r in (2,3) else 0
    return ft


def forms(e):
    return [(j,list(taps(e.program,s))) for j,s in enumerate(e.sites)]


def exact(e):
    """Index for each reachable operation all of its possible constructions."""
    matrix=decoder()
    actions=[]
    rows=[]
    for j,ls in forms(e):
        if not ls:continue
        actions.extend((j,lit) for lit in ls)
        rows.append(e.changed(j,ls))
    after=np.concatenate(rows)
    achieved=matrix[after]
    old=matrix[e.before]
    achieved[np.isin(achieved,old)]=-1
    ids=np.arange(len(achieved))[:,None]+(achieved.astype(np.int64)<<16)
    u=np.unique(ids[ids>=0])
    require(len(actions)<65536,'action count')
    return np.asarray(actions,np.uint16),np.stack((u>>16,u&65535),-1).astype(np.uint16)


def catalog(a):
    boot()
    t=cpu()
    source,meta=domains.load(a.archive)
    keys=master(source)[:a.n]
    matrix=folds(meta['known'])
    split=[assign(['topology.1',skeleton(k)]) for k in keys]
    require(len(set(keys))==len(keys),'duplicate base')
    header=dict(archive=digest(a.archive),engine=code(),count=len(keys),keys=sha(raw([k.hex() for k in keys])),
             split=split,semantics=sha(matrix.tobytes()))
    # Small, immutable per-parent restart points.
    cache=sqlite3.connect(a.out.with_suffix('.sqlite'))
    cache.executescript('''
       create table if not exists plan(id int primary key,request blob);
       create table if not exists states(id int primary key,parent text unique,payload blob);
    ''')
    with cache:cache.execute('insert or ignore into plan values(0,?)',(raw(header),))
    require(cache.execute('select request from plan').fetchone()[0]==raw(header),'different plan')
    relations=[]
    actions=[]
    counts=Counter()
    held=Counter()
    print('plan',sha(raw(header)),Counter(split),Counter(matrix.tolist()),flush=True)
    for idx,(key,fold) in enumerate(zip(keys,split,strict=True)):
        prior=cache.execute('select parent,payload from states where id=?',(idx,)).fetchone()
        if prior:
            require(prior[0]==key.hex(),'changed parent')
            a0,b0=json.loads(zlib.decompress(prior[1]))
            act,rel=np.asarray(a0,np.uint16),np.asarray(b0,np.uint16).reshape(-1,2)
        else:
            act,rel=exact(Effects(key))
            with cache:cache.execute('insert into states values(?,?,?)',
                   (idx,key.hex(),zlib.compress(raw([act.tolist(),rel.tolist()]))))
        mask=matrix[rel[:,0]]==fold
        kept=rel[mask]
        n=len(kept)
        counts.update(n=1,edits=len(act),all=len(rel),used=n)
        held[fold]+=len(np.unique(kept[:,0]))
        relations.append(np.column_stack((np.full(n,idx,np.uint16),kept)))
        actions.append(np.column_stack((np.full(len(act),idx,np.uint16),act)))
        if not (idx+1)%100:print('compiled',idx+1,dict(counts),dict(held),cpu()-t,flush=True)
    cache.close()
    result=dict(keys=np.asarray([list(k.ljust(84,b'\0')) for k in keys],np.uint8),
                edits=np.concatenate(actions),labels=np.concatenate(relations),orbits=matrix)
    p=save(a.out,header,result)
    print('universe',p,dict(counts),dict(held),a.out.stat().st_size,cpu()-t,
          resource.getrusage(0).ru_maxrss,flush=True)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(z['config'].tobytes())
        require(m['engine']==code(),'incompatible targets')
        data={k:z[k] for k in z.files if k!='config'}
    keys=[b[:4+4*int(b[1])].tobytes() for b in data['keys']]
    require(sha(raw([k.hex() for k in keys]))==m['keys'],'changed base')
    require(np.all(data['orbits'][data['labels'][:,1]]==np.asarray(m['split'])[data['labels'][:,0]]),
            'overlap')
    return data,m,keys


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--n',type=int,default=810)
    catalog(p.parse_args())

