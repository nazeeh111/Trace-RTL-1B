"""Conditional cost as a function of edge polarity.

Every mode of an internal wire may be complemented independently. The
price is unchanged when *all* modes are complemented, so its Walsh
expansion has no odd terms. We fit the mean and second-order terms to
the exact continuation costs. The features use only the supplied subtask,
never a parent program, its syntax, a score or a decomposition label.
"""
from exhaust import (load,get,connect,instance,raw,sha,Path,require,np,Counter,db_open,time,
                     resource,argparse,zlib,json,code as source)
from symbols import cof,basis,lru_cache
import struct


def code():return sha(Path(__file__).read_bytes()+source().encode())


def indices(mask):
    return tuple(i for i in range(mask.bit_length()) if mask>>i&1)


@lru_cache(65536)
def four(d,t,i):
    unit=basis(d)[0]
    a,b=cof(d,t,i)
    return (unit^(a|b),a&~b,b&~a,a&b)


DIM=52


def describe(c,u,unique):
    """Joint distribution of two Boolean derivatives at each local pin.

    Count the four responses of a function (00,10,01,11) when toggling
    one pin, jointly for each pair of modes. The other pins are uniform.
    Min, max and mean across pins remove dependence on input order.
    """
    vals=[c.outputs[u][i] for i in unique]
    n=len(vals)
    pins=c.axes[u]
    out=np.empty((len(pins),n,n,16),dtype=np.float32)
    for j,pin in enumerate(pins):
        sets=[four(c.d,x,pin) for x in vals]
        out[j]=[[[(x&y).bit_count() for x in l for y in r] for r in sets] for l in sets]
    out*=1./(1<<c.d)
    f=np.empty((n,n,DIM),np.float32)
    f[:,:,:16]=out.mean(0)
    f[:,:,16:32]=out.max(0)
    f[:,:,32:48]=out.min(0)
    f[:,:,48]=np.eye(n,dtype=np.float32)
    f[:,:,49]=len(pins)*.25
    f[:,:,50]=1./n
    f[:,:,51]=float(len(c.splits[u]))/((1<<(len(pins)-1))-1)
    return f


@lru_cache(16)
def bits(n):
    """Phase spins with the first spin pinned to positive."""
    require(1<=n<=16,'spin limit')
    return (1.-2.*((np.arange(1<<(n-1))[:,None]>>(np.arange(n)-1).clip(0))&1)*
            (np.arange(n)>0)).astype(np.float32)


def label(c,u,group):
    unique=indices(c.active[u])
    n=len(unique)
    signs=bits(n)
    phases=np.asarray(group['groups'])
    require(np.array_equal(1-2*((phases[:,None]>>np.array(unique))&1),signs),'phase order')
    scores=np.asarray(group['values'],dtype=np.float32)
    residual=scores-scores.mean()
    pairs=(signs.T*residual)@signs/len(scores)
    pairs[np.diag_indices(n)]=0.
    y=describe(c,u,unique)
    return y,scores,pairs


def convert(r,item):
    c=instance(r)
    out=[]
    for u in sorted(c.splits):
        if u==c.root:continue
        x,t,coeff=label(c,u,item['values'][str(u)])
        out.append((u,x,t,coeff))
    return out


def stream(parts):
    blocks=[]
    for u,x,t,coeff in parts:
        blocks.extend((bytes((u,len(x))),x.astype('<f2').tobytes(),t.astype('u1').tobytes(),
                       coeff.astype('<f2').tobytes()))
    return zlib.compress(b''.join(blocks),3)


def unpack(data):
    view=memoryview(zlib.decompress(data))
    p=0
    result=[]
    while p<len(view):
        u,n=view[p:p+2]
        p+=2
        a=n*n*DIM
        x=np.frombuffer(view,dtype='<f2',count=a,offset=p).reshape(n,n,DIM)
        p+=a*2
        t=np.frombuffer(view,dtype='u1',count=1<<(n-1),offset=p)
        p+=len(t)
        coeff=np.frombuffer(view,dtype='<f2',count=n*n,offset=p).reshape(n,n)
        p+=n*n*2
        result.append((u,x,t,coeff))
    require(p==len(view),'array alignment')
    return result


def database(book,path):
    return db_open(path,dict(engine=code(),parents=sha(raw(book))))


def gather(a):
    book=load(a.book)
    src=connect(book,a.labels)
    dst=database(book,a.out)
    for k in a.fold:
        totals=Counter()
        tick=time.process_time()
        for i,r in enumerate(book['parts'][k][:a.end]):
            if i%a.lanes!=a.lane:continue
            prev=dst.execute('select parent,item from attempts where fold=? and idx=?',(k,i)).fetchone()
            if prev:
                require(prev[0]==r['digest'],'identity')
                data=unpack(prev[1])
            else:
                item=get(src,k,i,r)
                require(item is not None,'missing teacher')
                data=convert(r,item)
                blob=stream(data)
                check=unpack(blob)
                require(stream(check)==blob,'feature round trip')
                with dst:dst.execute('insert into attempts values(?,?,?,?)',(r['digest'],k,i,blob))
            totals.update(parents=1,groups=len(data),scores=sum(len(v[2]) for v in data),
                        edges=sum(len(v[1])**2 for v in data))
            if totals['parents'] in (2,100) or totals['parents']%500==0:
                print(k,i,dict(totals),round(time.process_time()-tick,2),flush=True)
        print('complete',k,dict(totals),resource.getrusage(0).ru_maxrss,round(time.process_time()-tick,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','labels','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],nargs='+',default=['train','selection'])
    p.add_argument('--end',type=int)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--lane',type=int,default=0)
    gather(p.parse_args())
