"""Recover the causal second action from an archived transition.

The archived transition stores a terminal circuit, never an address
label for training. Rebuild the old full neighborhood, redo the
counterfactual payoff against the entire one-step neighborhood, then
test that directing a second edit to that position can recover the
same witness. Address labels are *sufficient*, not necessarily unique.
"""
from precursor import (Path,raw,json,sha,np,torch,require,resource,sqlite3,Counter,
     Index,Potential,time,argparse,fee,key_for,ptr,C,HERE,Batch,SIZE,CELLS,array,
     lru_cache,code as history,digest,sample,zlib)
from successor_set import winners

SITES=CELLS+1
TYPES=('skip','replace_and','replace_xor','edge','insert_and','insert_xor','share_and','share_xor')
KINDS=len(TYPES)


def code():return sha(Path(__file__).read_bytes()+(HERE/'focus.cpp').read_bytes()+history().encode())


@lru_cache(1)
def kernel():
    k=C.CDLL(str(HERE/'_focus.so')).focus
    k.restype=C.c_int
    k.argtypes=[C.c_int]+[C.c_void_p]*6
    return k


def addresses(x):
    a=x.meta[:,10:14]
    slots=np.array([0,1,3,4,6],np.int32)[a[:,0]]+a[:,3]
    require((slots>=0).all() and (slots<KINDS).all() and
             (a[:,1]>=0).all() and (a[:,1]<SITES).all(),'bad edit family')
    return KINDS*a[:,1]+slots


def branch(rules,key,positions,cap=512):
    mask=np.zeros(SITES*KINDS,np.uint8)
    mask[positions]=1
    w=array(key)
    while True:
        data=np.zeros((cap,SIZE),np.uint8)
        out=np.zeros((cap,4),np.uint64)
        meta=np.zeros((cap,16),np.int32)
        n=kernel()(cap,*ptr(w,rules.lookup,mask,data,out,meta))
        require(n>=0,'invalid focused expansion')
        if n<=cap:return Batch(data[:n],out[:n],meta[:n])
        cap=n


def payoff(full,scale):
    m=full.masks[:,0]
    price=fee(full.meta)//1024
    keep=np.flatnonzero((m&scale.flag==scale.flag)&(price<scale.price[m]))
    gain=scale.gain(m[keep],price[keep])
    position=addresses(full)[keep]
    return keep,gain,position


def check(rules,key,full,rng):
    both=branch(rules,key,np.arange(SITES*KINDS),len(full))
    for k in ('acts','masks','meta'):
        require(np.array_equal(getattr(full,k),getattr(both,k)),'different complete neighborhood')
    sites=np.unique(addresses(full))
    q=rng.choice(sites,size=min(4,len(sites)),replace=False)
    some=branch(rules,key,q)
    active=addresses(some)
    require(np.isin(active,q).all(),'unexpected site')
    included=set(some.keys())
    reference=full.keys()
    expected={reference[i] for i in np.flatnonzero(np.isin(addresses(full),q))}
    # Suppressing an earlier producer may expose duplicates formerly
    # removed by the builder's first-seen policy.
    require(expected<=included<=set(reference),'focus coverage')


def trace(rules,key,scale,record):
    full=rules.expand(key,31,16384)
    n,margin,best=winners(full,scale,6)
    require(best==record['found'] and margin==record['margin'] and n==record['good'] and
            len(full)==record['n'],'outcome replay')
    ix,gain,at=payoff(full,scale)
    require(len(ix)==n and len(ix)>0,'no improvement')
    # Store the best payoff and a concrete witness for each address.
    per={}
    for i,y,h in zip(ix,gain,at,strict=True):
        if int(h) not in per or per[int(h)][0]<y:
            per[int(h)]=int(y),int(i)
    items=[]
    for address,(val,i) in sorted(per.items()):
        pointed=branch(rules,key,[address])
        k=key_for(full.acts[i])
        require(k in pointed.keys() and (addresses(pointed)==address).all(),'failed to recreate witness')
        items.append([address,val,len(pointed),k.hex()])
    return items


def relabel(r,index,idx):
    started=time.process_time()
    key=bytes.fromhex(r['parent']['key'])
    x=index.rules.expand(key,31,16384)
    if idx%31==0:check(index.rules,key,x,np.random.default_rng(idx))
    targets=[]
    if any(d['found'] for d in r['decisions']):
        scale=Potential.make(index,x)
        for i,d in enumerate(r['decisions']):
            if not d['found']:continue
            changed=bytes.fromhex(d['key'])
            require(key_for(x.acts[d['at']])==changed,'wrong first step')
            targets.append([i,trace(index.rules,changed,scale,d)])
    return dict(parent=r['parent'],targets=targets,cpu=time.process_time()-started)


def connect(path,spec):
    db=sqlite3.connect(path,timeout=45.)
    with db:
        db.executescript('create table if not exists setup(id integer primary key, spec blob);'
             'create table if not exists sites(idx integer primary key, data blob);')
        db.execute('insert or ignore into setup values(0,?)',(raw(spec),))
    require(db.execute('select spec from setup where id=0').fetchone()[0]==raw(spec),'version change')
    return db


def entry(db,i):
    row=db.execute('select data from sites where idx=?',(i,)).fetchone()
    return json.loads(zlib.decompress(row[0])) if row else None


def prepare(a):
    index,_=Index.restore(a.index)
    spec,data=sample(a,index)
    schema=dict(engine=code(),sampling=spec,parents=list(map(digest,data)))
    return index,schema,data


def run(a):
    torch.set_num_threads(1)
    start=time.process_time()
    index,spec,data=prepare(a)
    db=connect(a.out,spec)
    print('setup',sha(raw(spec)),[len(rows) for rows in data],flush=True)
    counts=Counter()
    total=Counter()
    for part,rows in enumerate(data):
        for j,r in enumerate(rows):
            idx=part*10000+j
            item=entry(db,idx)
            if item is None:
                item=relabel(r,index,idx)
                with db:db.execute('insert into sites values(?,?)',(idx,zlib.compress(raw(item))))
            require(item['parent']==r['parent'],'bad parent')
            total.update(n=1,cpu=item['cpu'],positive=len(item['targets']))
            for i,sites in item['targets']:
                counts.update(TYPES[h%KINDS] for h,v,n,k in sites)
                total.update(addresses=len(sites),children=sum(n for h,v,n,k in sites))
            if j%64==0 or j+1==len(rows):
                print(part,j,dict(total),dict(counts),round(time.process_time()-start,4),
                      resource.getrusage(0).ru_maxrss,flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('index','db','out'):p.add_argument(k,type=Path)
    p.add_argument('--train',type=int,default=512)
    p.add_argument('--dev',type=int,default=96)
    p.add_argument('--tail',action='store_true')
    return p


if __name__=='__main__':run(parser().parse_args())
