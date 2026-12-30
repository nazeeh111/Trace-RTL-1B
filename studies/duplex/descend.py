"""Two decisions in an open graph, supervised by their joint outcome.

No deployed proposal may miss an instruction. For an intermediate state
we allow missing instructions and higher fees. Each rollout applies all
allowed terminal repairs. Missing a repair at this horizon supplies a
finite-budget outcome, never a statement about global infeasibility.
"""
from capabilities import (Path,read,restore,raw,json,require,cpu,Counter,sha,Program,STUDIES,
    zlib,gc,code as generator,dataclass,lru_cache,time,np,torch,outcome,stamp,challenge,
    pack,unpack,key_for,truth,orient,assignments,Instantiated,validate,sqlite3,training,
    Spectrum,Batch,argparse,array,EDIT,COST)
from seeds import db_open,fetch
import resource


def code():return sha(Path(__file__).read_bytes()+generator().encode())


def fee(m):
    # Integer price of the repeated logic, followed by path and pin
    # tie breakers. Does not claim to represent mapped area or timing.
    return (m[:,0]*1024+np.maximum(0,m[:,6]-2)*1024+m[:,6]*96+
            (m[:,3]+m[:,4])*8+m[:,1])


COUNT=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype(np.int16)


def bits(x):
    return COUNT[x.ravel().view(np.uint8).reshape(len(x),-1)].sum(1).astype(np.int16)


def distance(x,mask):
    return np.stack([bits(mask&~u) for u in x.masks.T],axis=1)


def cheapest(x,mask):
    valid=x.masks[:,0]&mask==mask
    ok=np.flatnonzero(valid)
    if not len(ok):return
    return int(ok[fee(x.meta[ok]).argmin()])


def sample(x,mask,origin,n,rng):
    # Half the draw comes from the gap between the current price and
    # an incomplete circuit. Keep price-increasing feasible actions too.
    d=distance(x,mask)
    fit=fee(x.meta)
    budget=.001*(fit-origin)
    full=d[:,0]==0
    success=full&(fit<origin)
    terms=d@np.array([1.,.9,.6,.3])
    bias=np.clip(budget,-6.,10.)+terms*2.
    must=[(full&~success,.25),(full&success,.125),((~full)&(budget<0),.375),
          ((~full)&(budget>=0),.25)]
    keep=[]
    taken=np.zeros(len(d),bool)
    for q,p in must:
        stats=rng.gumbel(size=len(x))*4.-bias
        idx=np.flatnonzero(q)
        ix=idx[np.argsort(-stats[idx],kind='stable')[:round(n*p)]]
        keep.extend(ix.tolist())
        taken[ix]=True
    if len(keep)<n:
        idx=np.flatnonzero(~taken)
        rank=rng.gumbel(size=len(x))*4.-bias
        keep.extend(idx[np.argsort(-rank[idx],kind='stable')[:n-len(keep)]].tolist())
    return np.array(keep[:n],np.int32)


def verify(key,values):
    r=unpack(key)
    valid=assignments(r,values)
    return Instantiated.checked(values,r,[valid[t][0] for t in values])


def example(a,source,spectrum,rng,slot):
    t=cpu()
    original,v,keys=source
    root=keys[slot]
    mask=spectrum.target(v)
    base=spectrum.evaluate([root])
    require(int(base.masks[0,0])&mask==mask,'invalid starting cell')
    cost=int(fee(base.meta)[0])
    top=spectrum.expand(root,a.first,16384)
    ix=cheapest(top,mask)
    greedy=int(fee(top.meta)[ix]) if ix is not None else 10**8
    direct=min(cost,greedy)
    first=key_for(top.acts[ix]) if greedy<cost else root
    selection=sample(top,mask,cost,a.fanout,rng)
    info=dict(teacher=slot,parent=original['digest'],root=root.hex(),demand=mask,count=len(top),
              valid=int((top.masks[:,0]&mask==mask).sum()),cost=cost,greedy=direct,
              baseline=first.hex(),pick=selection.tolist(),charges=0)
    batch=top.take(selection)
    examples=[]
    best=direct
    final=first
    for j,key in enumerate(batch.keys()):
        x=spectrum.expand(key,a.last,2048)
        info['charges']+=len(x)
        where=cheapest(x,mask)
        record=dict(path=key.hex(),after=key_for(x.acts[where]).hex() if where is not None else None,
                    charge=len(x))
        if where is not None:
            record.update(fee=int(fee(x.meta[where:where+1])[0]),repair=x.meta[where,10:].tolist())
            if record['fee']<best:
                final=bytes.fromhex(record['after'])
                best=record['fee']
        examples.append(record)
    good=verify(final,v)
    info.update(best=best,final=final.hex(),examples=examples)
    if a.check:
        g=good.graph(original['width'],'linear')
        info['proof']=validate(v,original['width'],{sha(g.binary()):g})
    info['cpu']=cpu()-t
    return info


def tally(info,d):
    cost=info['cost'];greedy=info['greedy'];best=info['best']
    d.update(n=1,single=greedy<cost,extra=best<greedy,
             first=info['count'],valid=info['valid'],cpu=info['cpu'],labels=len(info['pick']),
             trials=info['charges'],gates=cost//1024-best//1024)
    tags=set()
    for step in info['examples']:
        if step['after'] is not None:
            d.update(repair=1)
            if step['fee']<greedy:
                x=unpack(bytes.fromhex(step['path']))
                d.update(deep=1)
                tags.add('uphill' if x.cost>unpack(bytes.fromhex(info['root'])).cost else 'other')
    d.update(tags)


def run(a):
    data=training(a.src,a.book,a.n)
    modes=sorted({challenge(t) for r,v,p in data for t in v})
    spectrum=Spectrum.make(modes)
    identity=sha(raw([(r['digest'],[h.hex() for h in p]) for r,v,p in data]))
    meta=dict(source=identity,modes=modes,engine=code(),n=a.n,first=a.first,last=a.last,
              seed=a.seed,fanout=a.fanout,proof=a.check,how=a.how)
    print('records',sha(raw(meta)),len(modes),flush=True)
    db=db_open(a.out,meta)
    d=Counter()
    for j in range(a.start,a.n,a.step):
        src=data[j]
        r,v,p=src
        if not p:continue
        rng=np.random.default_rng(a.seed+j)
        slot=0 if a.how=='top' else int(rng.integers(len(p)))
        key=r['digest'],'train',j
        result=fetch(db,key)
        if result is None:
            result=example(a,src,spectrum,rng,slot)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(result),6)))
        require(result['parent']==r['digest'] and result['root']==p[slot].hex(),'wrong record')
        tally(result,d)
        if d['n']<=3 or d['n']%8==0:
            print(j,dict(d),resource.getrusage(0).ru_maxrss,flush=True)
    print('finished',dict(d))


def options():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','out'):p.add_argument(k,type=Path)
    for k,v in dict(seed=9132,first=31,last=5,start=0,step=1,n=32,fanout=96).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--how',choices=['top','random'],default='top')
    p.add_argument('--check',action='store_true')
    return p


if __name__=='__main__':run(options().parse_args())

