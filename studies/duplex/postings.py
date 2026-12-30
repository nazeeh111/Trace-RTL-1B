"""Cheap inverted-list baseline and multiple genuine witnesses per goal."""
from obligations import (Path,sha,require,code as verifier,C,ptr,HERE,lru_cache,read_ledger,Library,
             encode,score,np,torch,STOP,PINS,MAX,time,argparse,raw,json,truth_set,Counter,
             dataclass,unpack_masks,resource)


def code():return sha(Path(__file__).read_bytes()+(HERE/'postings.cpp').read_bytes()+verifier().encode())


@lru_cache(1)
def native():
    v=C.CDLL(str(HERE/'_postings.so'))
    for f,s,t in ((v.postings3,1,2),(v.lookup3,4,4)):
        f.argtypes=[C.c_int]*s+[C.c_void_p]*t
        f.restype=C.c_int
    return v


@dataclass
class Index:
    table:object
    layout:object

    @classmethod
    def build(cls,book,subset=None):
        if subset is None:subset=np.arange(len(book.rows),dtype=np.int32)
        require(subset.ndim==1 and len(subset)>0 and np.all(subset>=0) and np.all(subset<len(book.rows))
                and np.all(np.diff(subset.astype(int))>0),'catalog order')
        n=len(subset)
        table=np.empty((256,(n+63)//64),np.uint64)
        rows=book.language[subset]
        require(rows.dtype==np.uint64 and rows.shape==(n,4),'programs')
        result=native().postings3(n,*ptr(rows,table))
        require(result==n,'invalid catalog')
        return cls(table,np.concatenate([subset.astype(np.int32),np.array([-1],np.int32)]))

    def search(self,q,k):
        require(q.ndim==3 and q.shape[2]==4 and q.dtype==np.uint64 and len(q)>0 and
           1<=q.shape[1]<=64 and 1<=k<=512 and (q.any(2).any(1)).all(),'lookup dimensions')
        n=len(q)
        candidates=np.empty((n,k),np.int32)
        stats=np.empty(2,np.uint64)
        result=native().lookup3(len(self.layout)-1,q.shape[1],n,k,*ptr(self.table,q,candidates,stats))
        require(result==n,'invalid lookup')
        return self.layout[candidates],stats.tolist()


def test(a):
    torch.set_num_threads(1)
    start=time.process_time()
    q,y,meta=read_ledger(a.data,a.lib)
    lib=Library.read(a.lib)
    with np.load(a.data,allow_pickle=False) as f:
        split=f['split']
    train=np.flatnonzero(split==0)
    dev=np.flatnonzero(y[:,2]==1)
    fids=np.flatnonzero(y[:,2]==0)
    z=Index.build(lib)
    b=Index.build(lib,train)
    t=time.process_time()
    print('setup',len(lib.rows),len(train),z.table.nbytes,round(t-start,6),flush=True)
    for tag,index in [('full',z),('fit-only',b)]:
        for count in (1,a.keep):
            t=time.process_time()
            found,stats=index.search(q[dev],count)
            elapsed=time.process_time()-t
            if tag=='full':
                require(np.array_equal(found[:,0],y[dev,1]),'order disagrees with bounded teacher')
            else:
                require(np.all(split[found[found>=0]]==0),'leaked term')
            for i,labels in zip(dev[:128],found[:128],strict=True):
                all_rows=(np.arange(len(lib.rows)) if tag=='full' else train)
                ok=np.ones(len(all_rows),bool)
                for demand in q[i]:
                    if demand.any():ok &= np.any(lib.language[all_rows]&demand,axis=1)
                require(np.array_equal(all_rows[ok][:count],labels[labels>=0]),'brute force')
            good=found[:,0]>=0
            beat=lib.table[found[good,0],0]<=lib.table[y[dev[good],1],0]
            print(tag,count,'dev',len(dev),int(good.sum()),int(beat.sum()),int((found>=0).sum()),
                  'cpu',round(elapsed,6),'blocks,unions',stats,flush=True)
    t=time.process_time()
    ids,stats=b.search(q[fids],a.keep)
    require(np.array_equal(ids[:,0],y[fids,1]),'missing teacher')
    cfg=dict(version=code(),library=meta['lib'],source=sha(a.data.read_bytes()),k=a.keep,
          parents=sha(fids.tobytes()),targets=sha(ids.tobytes()))
    elapsed=time.process_time()-t
    print('fit',cfg,'candidates',int((ids>=0).sum()),'multiple',int((ids[:,1]>=0).sum()),
          'cpu',round(elapsed,6),'blocks,unions',stats,flush=True)
    tmp=a.out.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,ids=ids,indices=fids,cfg=np.frombuffer(raw(cfg),np.uint8))
    tmp.replace(a.out)
    print('finish',sha(a.out.read_bytes()),round(time.process_time()-start,3),
          resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('lib','data','out'):p.add_argument(key,type=Path)
    p.add_argument('--keep',type=int,default=32)
    test(p.parse_args())

