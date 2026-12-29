"""Observe unresolved obligations after speculative gate insertions.

No implementation is generated and the completion solver is not used by
predict(). Independent projections are allowed to choose incompatible
witnesses. The learned model must recover the effect of this relaxation.
"""
from atlas_pairs import (Task,Relation,Counter,static,sha,raw,style,library,cpu,np,require,
        Path,db_open,zlib,time,resource,json,argparse,random,composition,position,path,
        N,base64,cases,recover,lru_cache,GATES,grammar,code as teacher)
from mesh import fetch
from lens import transitions,project,domain,controls,extend,sensor
import ctypes as C

HERE=Path(__file__).resolve().parent


def code():return sha(Path(__file__).read_bytes()+(HERE/'projection.cpp').read_bytes()+teacher().encode())


@lru_cache(None)
def backend():
    f=C.CDLL(str(HERE/'_projection.so')).project_pairs
    f.argtypes=[C.c_int]*4+[C.c_void_p]*11
    f.restype=C.c_int
    return f


def predict(task,seq):
    spec=task.spec
    n=len(spec)
    masks=task.bank
    prices=task.price
    tran,variants,costs=transitions()
    marg=project()
    require((spec.dtype,masks.dtype,prices.dtype,tran.dtype,variants.dtype,costs.dtype,marg.dtype)==
           (np.uint32,np.uint16,np.int32,np.uint8,np.int32,np.int32,np.uint16),'ABI mismatch')
    seq=np.ascontiguousarray(seq,dtype=np.int32)
    require(seq.shape==(len(seq),2) and 0<len(seq)<=len(grammar()) and spec.shape==(n,4)
          and len(prices)==len(masks) and marg.shape==(3,4,256) and tran.shape==(N,2,4,256)
          and variants.shape==costs.shape==(N,),'kernel sizes')
    q=np.zeros((len(seq),8),np.int32)
    p=np.zeros((len(seq),3,n),np.uint16)
    f=np.zeros((len(seq),n,5),np.float32)
    args=(spec,masks,prices,tran,variants,costs,marg,seq,q,p,f)
    require(all(x.flags.c_contiguous for x in args),'kernel arrays')
    ok=backend()(n,len(masks),N,len(seq),*(x.ctypes.data for x in args))
    require(0<=ok==int((q[:,0]>=0).sum()),'native code '+str(ok))
    return q,p,f


def checked(q,p,task,idx):
    seq=grammar()[idx]
    measured,_=task.run(seq)
    valid=measured[:,0]>=0
    require(np.array_equal(valid,q[idx,0]>=0),'invalid proposal')
    require(np.array_equal(measured[valid,2],q[idx[valid],0]-q[idx[valid],7]),'lower bound')
    for i in idx[valid]:
        alt=domain(task)
        for step in path(int(i)):alt=extend(alt,step)
        signals=sensor(alt,controls(task.rel))[:,64:112].reshape(task.rel.n,3,16)
        require(np.array_equal(signals!=0,(p[i].T[:,:,None]>>np.arange(16))&1),'projection')
    return measured


def run(a):
    from intervene import reader
    d,book,config=reader(a.book,a.labels)
    kind=config['source']
    lib=library()
    z=Counter()
    for i in range(a.start,a.end):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(d,key)
        require(v['parent']==key[0],'identity')
        b=base64.b64decode(v['cost'],validate=True)
        require(v['seal']==sha(b),'hash')
        s=np.frombuffer(b,np.uint8)
        task=Task(Relation(recover(r,kind),style(r,kind)),lib)
        t=cpu()
        q,p,f=predict(task,grammar())
        tc=cpu()-t
        ok=q[:,0]>=0
        require(np.array_equal(ok,s<255) and (q[ok,0]<=s[ok]).all(),'price')
        best=int(s.min())
        rng=np.random.default_rng(i)
        keys=np.flatnonzero(ok)
        order=keys[np.lexsort((rng.random(len(keys)),q[keys,0]))]
        idx=np.r_[order[:8],s.argmin(),rng.integers(len(s),size=24)]
        out=checked(q,p,task,idx)
        require(np.array_equal(np.where(out[:,0]<0,255,out[:,0]),s[idx]),'digest price')
        z.update(n=1,valid=int(ok.sum()),exact=int((q[ok,0]==s[ok]).sum()),cpu=tc,
                 reference=v['stats']['local'],best=best,lowest=int(q[order[0],0]))
        for k in (1,4,16,128,512):
            z['gap'+str(k)]+=int(s[order[:k]].min())-best
        if i-a.start<2 or z['n']%16==0:print(i,dict(z),flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','labels'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=32).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
