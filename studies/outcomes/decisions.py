"""Sample model-ready transitions from demonstrations of solved relations.

The rows were split before expansion in the V3 construction archive.
Only transitions still needing search are supervised. Terminal gates are
checked by the native solver before the neural ranker is called. Ground
truth is a *set* of actions. Negatives mean unobserved, not incorrect.
"""
from proposals import (Path,HERE,STUDY,torch,np,sha,raw,json,check,resource,os,sqlite3,
        argparse,cpu,zlib,Counter,defaultdict,freeze,checked_source,task,read_rows,create,
        code as ancestor)
from functools import lru_cache
import ctypes as C

F=64
H=32


def code():
    return sha(b''.join((p.read_bytes() for p in (Path(__file__),HERE/'scout.cpp',
         STUDY/'grafts'/'packed256.cpp')))+ancestor().encode())


@lru_cache(1)
def native():
    f=C.CDLL(str(HERE/'_scout.so')).observe_moves
    f.restype=C.c_int
    f.argtypes=[C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
    return f


def arrays(batch):
    n=len(batch[0].inputs)
    check(2<=n<=10 and 1<=len(batch)<=4096 and all(len(p.inputs)==n and
          0<p.mask.bit_length()<=256 and not p.mask&(p.mask+1) and len(p.allowed)==4 and
          all(v>=0 and v<=p.mask for v in p.allowed+p.inputs) for p in batch),'bad dimensions')
    payload=b''.join(v.to_bytes(32,'little') for p in batch for v in p.allowed+p.inputs)
    return np.frombuffer(payload,np.uint64).reshape(len(batch),n+4,4)


def observe(batch):
    source=arrays(batch)
    b,n=len(batch),len(batch[0].inputs)
    x=np.zeros((b,n*(n-1)*10,F),np.int8)
    rank=np.full(x.shape[:2],-1,np.int32)
    ret=native()(b,n,source.ctypes.data,x.ctypes.data,rank.ctypes.data)
    check(ret==1,'transition features '+str(ret))
    check(np.all(x[...,3]==(rank>=0)*64),'support mismatch')
    return x,rank


def choose(batch,k,rng):
    # All observed positives first, then hard negatives from the default
    # beam, then uniformly sampled legal alternatives. Sampling is
    # invariant to execution order, including after checkpoint recovery.
    x,r=observe([task(v)[1] for v in batch])
    b,m=r.shape
    ids=np.zeros((b,m),bool)
    index=[(i,j) for i,row in enumerate(batch) for j in row[-1]]
    if index:
        i,j=zip(*index)
        ids[i,j]=True
    pos=ids&(r>=0)
    neg=(~ids)&(r>=0)
    live=pos.any(1)&neg.any(1)
    h=r.copy()
    h[~neg]=1<<29
    hard=h.argsort(1,kind='stable').argsort(1)<max(1,k//3)
    priority=rng.random(r.shape)+(~hard)
    priority[pos]=-1.
    priority[r<0]=10.
    take=priority.argsort(1,kind='stable')[:,:k]
    check(k<=m and pos.sum(1).max()<=k,'sample cap')
    row=np.arange(b)[:,None]
    out=x[row,take][live]
    # Three int8 states. 0 missing, 1 unknown, 2 demonstrated.
    y=((r>=0).astype(np.int8)+pos)[row,take][live]
    values=r[row,take][live]
    check(not (y[:,0]!=2).any() and np.all((y>0)==(values>=0)),'sample alignment')
    return out,y,values,Counter(states=b,selected=int(live.sum()),missing=int((~pos.any(1)).sum()),
          moves=int((r>=0).sum()),positive=int(pos.sum()),observed=int(ids.sum()),
          distinct=int(live.sum()),negatives=int((y==1).sum()))


def take(src,i,samples,seed):
    blocks=defaultdict(list)
    for k,row in read_rows(src.execute('select digest,body from records where i=? order by part,n',(i,))):
        blocks[len(row[0])].append(row)
    counts=Counter()
    rows=[]
    rng=np.random.default_rng(seed+i)
    for n,block in sorted(blocks.items()):
        for off in range(0,len(block),128):
            group=block[off:off+128]
            x,y,r,d=choose(group,samples,rng)
            rows.append((x,y,r))
            counts.update(d)
    q,v,t=[np.concatenate(z) for z in zip(*rows,strict=True)]
    check(len(q)==counts['selected'] and np.max(t)<32768,'bad transition')
    return (q,v,t.astype('<i2')),dict(counts)


def encode(data,counts):
    return zlib.compress(raw(counts)+b'\n'+b''.join(x.tobytes() for x in data),2)


def decode(payload,k):
    meta,v=zlib.decompress(payload).split(b'\n',1)
    counts=json.loads(meta)
    n=counts['selected']
    check(len(v)==n*k*(F+3),'record size')
    x=np.frombuffer(v,dtype=np.int8,count=n*k*F).reshape(n,k,F)
    y=np.frombuffer(v,dtype=np.int8,count=n*k,offset=n*k*F).reshape(n,k)
    r=np.frombuffer(v,dtype='<i2',offset=n*k*(F+1)).reshape(n,k)
    return (x,y,r),counts


def read(d,i,k):
    record=d.execute('select hash,payload from batches where i=?',(i,)).fetchone()
    if not record:return
    h,payload=record
    check(h==sha(payload),'corrupt transition')
    return decode(payload,k)


def train_data(a):
    freeze()
    t=cpu()
    d,cfg=checked_source(a.source)
    check(40<=a.end<=1024 and a.end%8==0 and 6<=a.samples<=20,'scope')
    stamp=dict(code=code(),source=cfg,samples=a.samples,seed=a.seed)
    print('sample',sha(raw(stamp)),round(cpu()-t,4),flush=True)
    dst=create(a.out,stamp)
    total=Counter()
    for i in range(0,a.end,8):
        rec=read(dst,i,a.samples)
        if rec is None:
            batch,c=take(d,i,a.samples,a.seed)
            payload=encode(batch,c)
            with dst:dst.execute('insert into batches values(?,?,?)',(i,sha(payload),payload))
            rec=read(dst,i,a.samples)
            check(rec[1]==c and all(np.array_equal(v,w) for v,w in zip(rec[0],batch,strict=True)),
                   'corrupt reproduction')
        total.update(rec[1])
        if i%32==0 or i==a.end-8:
            print(i,dict(total),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','out'):p.add_argument(key,type=Path)
    for key,v in dict(samples=20,seed=9349,end=1024).items():
        p.add_argument('--'+key,type=int,default=v)
    train_data(p.parse_args())
