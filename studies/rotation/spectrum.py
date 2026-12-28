"""Observe the consequences of moving a switch across the fill boundary.

An offset bit moved to the output side translates the lane mask on
each control row. In frequency space this is a phase change. Take the
Walsh transform on the control cube and the ordinary Fourier transform
on the cycle of lane positions. This preserves pairwise alignment
regardless of the absolute wire numbering. No cell counts, mapped
metrics or control-decoder sizes are passed to a policy.
"""
from assign import (Path,Motion,sha,raw,cpu,require,fetch,db_open,config,np,time,
      restore,load,Counter,lru_cache,json,argparse,resource,zlib,code as ledger)
from observe import header
import base64


def code():return sha(Path(__file__).read_bytes()+ledger().encode())


@lru_cache(32)
def frequencies(n):
    # Eight bands, with zero padding for very narrow words.
    p=n.bit_length()-1
    return np.exp((-2j*np.pi/n)*np.outer(np.arange(n),np.arange(1,9))).astype(np.complex64)


@lru_cache(32)
def orders(n):return np.array([z.bit_count() for z in range(n)],np.int32)


def hadamard(z):
    n=z.shape[1]
    h=z.copy()
    m=1
    while m<n:
        part=h.reshape(len(h),n//(2*m),2,m,-1)
        lo=part[:,:,0].copy()
        hi=part[:,:,1]
        part[:,:,0]=lo+hi
        part[:,:,1]=lo-hi
        m*=2
    return h/n


def entropy(p,axis):
    return -np.sum(p*np.log(np.maximum(1.e-12,p)),axis=axis)


def phase(s,subsets):
    m=s.width
    n=s.n
    missing=(s.image()==-1).astype(np.float32)
    known=(s.image()!=-2).astype(np.float32)
    d=np.asarray(s.offsets,np.int32)%m
    v=np.array(subsets,np.int32)
    require(v.ndim==1 and 0<len(v) and v.min()>=0 and v.max()<m,'invalid placement')
    # The coefficient of a translated word is the original coefficient
    # multiplied by a phase for each bit already placed downstream.
    table=frequencies(m)
    pattern=missing@table/m
    pos=v[:,None]&d[None,:]
    z=pattern[None,:,:]*table[pos]
    amplitude=np.abs(hadamard(z))
    power=amplitude**2
    e=power.sum(1,keepdims=True)
    normalized=power/np.maximum(1.e-10,e)
    # Spectral intensity, alignment, peak and sparsity per band.
    r=orders(n)[None,:,None]/s.ctrl
    out=np.stack([e[:,0],amplitude[:,0],amplitude.max(1),amplitude.sum(1),
                normalized[:,0],normalized.max(1),(normalized**2).sum(1),
                entropy(normalized,1)/np.log(n),(normalized*r).sum(1),
                (normalized*r**2).sum(1)],axis=2).astype(np.float32)
    # Ignore DC aliases on small words.
    out[:,m//2:]=0
    q=(v[:,None]>>np.arange(7))&1
    use=np.arange(7)<s.k
    activity=np.stack([q,np.broadcast_to(use,q.shape),
        np.broadcast_to(np.mean((d[:,None]>>np.arange(7))&1,axis=0),q.shape)],2)
    a=missing.mean(1)
    geom=np.stack([v/m,(m-1-v)/m,q.sum(1)/s.k,pos.mean(1)/m,
                    pos.std(1)/m],1)
    fixed=np.array([s.k/7.,s.ctrl/9.,known.mean(),a.mean(),a.std(),
                len(np.unique(d))/m,d.mean()/m,d.std()/m],np.float32)
    features=np.concatenate([np.broadcast_to(fixed,(len(v),8)),geom,
                      activity.reshape(len(v),-1),out.reshape(len(v),-1)],1).astype(np.float32)
    require(features.shape==(len(v),114) and np.isfinite(features).all(),'observations')
    return features,z


def test(s):
    from assign import mask_family
    rows=mask_family(s)
    seq=list(range(s.width))
    x,z=phase(s,seq)
    raw_windows=np.array([[(v>>k)&1 for k in range(s.n)] for row in rows for v in row],
              np.float32).reshape(s.width,s.width,s.n).transpose(0,2,1)
    expected=raw_windows@frequencies(s.width)/s.width
    require(np.max(np.abs(z-expected))<1.e-5,'phase sign')
    require(np.max(np.abs(hadamard(hadamard(z))*s.n-z))<1.e-5,'Walsh transform')
    for j in (0,len(seq)-1):
        y,_=phase(s,[seq[j]])
        require(np.max(np.abs(x[j]-y[0]))<1.e-5,'batch dependence')
    return float(np.max(np.abs(z-expected)))


def settings(cfg):return dict(training=cfg,engine=code(),width=114)


def encode(a):
    b=load(a.book)
    cfg=config(b)
    src=db_open(a.prices)
    require(cfg==header(src),'price table')
    dst=db_open(a.out,settings(cfg))
    t=cpu()
    maxerr=0.
    records=Counter()
    for part in a.fold:
        for i,r in enumerate(b['parts'][part][:a.end]):
            key=r['digest'],part,i
            q=fetch(src,key)
            require(q and q['parent']==key[0] and q['seal']==sha(raw(q['data'])),'input identity')
            h=fetch(dst,key)
            if not h:
                s=restore(r)
                x,_=phase(s,list(range(s.width)))
                bits=x.astype('<f2').tobytes()
                h=dict(parent=key[0],teacher=q['seal'],content=sha(bits),
                      features=base64.b64encode(bits).decode())
                with dst:dst.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(h),3)))
            require(h['parent']==key[0] and h['teacher']==q['seal'] and
                  sha(base64.b64decode(h['features']))==h['content'],'entry')
            records.update(n=1,table=r['width'])
            if i<a.test:maxerr=max(maxerr,test(restore(r)))
            if i in (0,100) or (i+1)%512==0:print(part,i,dict(records),cpu()-t,maxerr,flush=True)
    print('PASS',dict(records),maxerr,cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','prices','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',nargs='+',choices=('train','selection'),default=['train','selection'])
    for k,v in dict(end=4096,test=32).items():p.add_argument('--'+k,type=int,default=v)
    encode(p.parse_args())

