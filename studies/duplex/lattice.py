"""Cross-evaluate reusable circuits on a complete lattice of instruction sets.

All 262,144 subsets include addition and subtraction. Other arithmetic
and pairwise logical instructions are optional. This is an internal
symbolic search space. It has only twenty different operations and is
never a measure of independent processor performance.
"""
from weaver import (Path,np,sha,raw,json,require,unpack,pack,Program,truth,Spectrum,torch,cpu,
        resource,Counter,argparse,challenge,time,END,decode,stream,condition,FEES,io,zlib,sqlite3,
        Corpus,fee,key_for,db_open,fetch,novelty,defaultdict,gzip,Rule,suite,code as generator,
        write,network,outcome_set,tasks)
from capabilities import C,ptr,HERE,SIZE,array,PIN_LIMIT
from functools import lru_cache
from dataclasses import dataclass


LIMIT=1<<29


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'signs.cpp').read_bytes()+
        (HERE/'hinge.cpp').read_bytes()+generator().encode())


def transform(key,i):
    require(0<=i<32,'polarity')
    r=unpack(key)
    def replace(s):
        z=s>>1
        if z not in (1,2):return s
        w=z-1
        return 2*(3-z if i&4 else z)+((s&1)^((i>>w)&1))
    gates=tuple((o,replace(a),replace(b),replace(c)) for o,a,b,c in r.gates)
    return pack(Program(r.pins,gates,tuple(replace(x)^((i>>(3+j))&1) for j,x in enumerate(r.roots))))


@lru_cache(1)
def native():
    f=C.CDLL(str(HERE/'_signs.so')).signed_domains
    f.argtypes=[C.c_int]+[C.c_void_p]*3
    f.restype=C.c_int
    return f


def variants(rules,b):
    n=len(b)
    result=np.empty((n,32),np.uint64)
    require(b.acts.shape==(n,SIZE) and b.acts.dtype==np.uint8 and
            rules.lookup.shape==(65536,4) and rules.lookup.dtype==np.uint64 and n>0,'signs')
    require(native()(n,*ptr(b.acts,rules.lookup,result))==n,'invalid permutation')
    require(np.array_equal(result[:,0],b.masks[:,0]),'wrong identity')
    return result


def need(rules):
    return rules.demand([(105,113),(105,178)])


def envelope(d):
    # In decreasing cardinality every proper superset has already paid
    # its cost. One dimension at a time is sufficient, in either order.
    n=len(d)
    require(n>1 and not (n&(n-1)),'not a full lattice')
    result=d.copy()
    for col in range(n.bit_length()-1):
        z=result.reshape(-1,2,1<<col)
        np.minimum(z[:,0],z[:,1],out=z[:,0])
    return result


def layer(x):
    return np.bincount(np.bitwise_count(x),minlength=21).tolist()


@dataclass
class Index:
    rules:object
    cost:object
    books:dict

    @classmethod
    def create(cls,rules):
        require(2<=len(rules.modes)<=20,'bounded vocabulary')
        return cls(rules,np.full(1<<len(rules.modes),LIMIT,np.int32),{})

    def fork(self):return Index(self.rules,self.cost.copy(),self.books.copy())

    def add(self,b,close=True):
        p=variants(self.rules,b) if close else b.masks[:,:1]
        price=fee(b.meta)
        if not len(price):return 0
        viable=(p&need(self.rules)==need(self.rules))&(price[:,None]<self.cost[p])
        i,j=np.nonzero(viable)
        if not len(i):return 0
        mask=p[i,j]
        money=price[i]
        # One winner per EXACT capability set. A fixed stable ordering
        # breaks ties, independent of host hashing.
        order=np.lexsort((money,mask))
        m=mask[order]
        winners=order[np.r_[True,m[1:]!=m[:-1]]]
        self.cost[mask[winners]]=money[winners]
        for k in winners:
            self.books[int(mask[k])]=(key_for(b.acts[int(i[k])]),int(j[k]))
        return len(winners)

    def universe(self):
        k=need(self.rules)
        a=np.arange(len(self.cost),dtype=np.uint32)
        return a[a&k==k]

    def labels(self):
        out=envelope(self.cost)
        require(out[-1]<LIMIT,'missing universal program')
        return out

    def entries(self):
        return [[k,int(self.cost[k]),v.hex(),t] for k,(v,t) in sorted(self.books.items())]

    def audit(self,chunk=2048):
        seen=0
        labels=self.labels()
        keys=sorted(self.books)
        for i in range(0,len(keys),chunk):
            ys=keys[i:i+chunk]
            b=self.rules.evaluate([transform(*self.books[j]) for j in ys])
            require(np.array_equal(b.masks[:,0],np.array(ys)) and
                    np.array_equal(fee(b.meta),self.cost[ys]),'corrupt signed witness')
            seen+=len(ys)
        for m in np.random.default_rng(37543).choice(self.universe(),size=32,replace=False):
            q=np.array(keys)
            require(self.cost[q[q&m==m]].min()==labels[m],'incorrect minimum')
        return seen

    def best(self,mask):
        price=self.labels()[mask]
        m=next(k for k in sorted(self.books) if self.cost[k]==price and k&mask==mask)
        return transform(*self.books[m])

    def snapshot(self,path,meta):
        cfg=dict(code=code(),profile=self.rules.modes,info=meta,entries=self.entries())
        comp=gzip.compress(raw(cfg),compresslevel=4,mtime=0)
        tmp=path.with_suffix('.writing')
        tmp.write_bytes(comp)
        tmp.replace(path)
        return sha(comp)

    @classmethod
    def restore(cls,path):
        cfg=json.loads(gzip.decompress(path.read_bytes()))
        require(cfg['code']==code(),'stale witness list')
        x=cls.create(Spectrum.make(map(tuple,cfg['profile'])))
        for k,f,key,i in cfg['entries']:
            require(0<=k<len(x.cost) and 0<f<LIMIT and 0<=i<32 and k not in x.books,'entry')
            x.cost[k]=f
            x.books[k]=(bytes.fromhex(key),i)
        x.audit()
        return x,cfg['info']


def improvement(was,now,tasks):
    delta=was[tasks]-now[tasks]
    units=was[tasks]//1024-now[tasks]//1024
    return dict(n=len(delta),wins=int((delta>0).sum()),points=int(delta.sum()),
          lower=int((units>0).sum()),lost=int((units<0).sum()),saved=int(units.sum()),
          mean=round(float((now[tasks]//1024).mean()),6),
          relative=round(float((1-(now[tasks]//1024)/(was[tasks]//1024)).mean())*100,6))


def original(a):
    torch.set_num_threads(1)
    t=time.process_time()
    with np.load(a.corpus,allow_pickle=False) as f:
        meta=json.loads(f['meta'].tobytes())
        fit=f['family'][:,0]>=26
        x=f['x'][fit]
        req=tasks(f['z'][fit])
        cost=f['fee'][fit]
    rules=Spectrum.make(map(tuple,meta['modes']))
    keys=[pack(decode(bytes(r[r!=END]))) for r in x]
    plain=Index.create(rules)
    closed=Index.create(rules)
    t1=time.process_time()
    for i in range(0,len(keys),2048):
        q=slice(i,i+2048)
        b=rules.evaluate(keys[q])
        require(np.array_equal(b.masks[:,0],req[q]) and np.array_equal(fee(b.meta),fee(cost[q])),'ledger')
        plain.add(b,False)
        closed.add(b)
        if i%8192==0:print(i,len(plain.books),len(closed.books),round(time.process_time()-t,3),flush=True)
    labels=closed.labels()
    m=closed.universe()
    stats=improvement(plain.labels(),labels,m)
    measured=time.process_time()-t1
    require(closed.audit()==len(closed.books),'witnesses')
    args=dict(source=sha(a.corpus.read_bytes()),rows=len(keys),space=len(m),ordinary=len(plain.books),
             signed=len(closed.books),gain=stats,hash=sha(labels.tobytes()))
    h=closed.snapshot(a.out,args)
    q,r=Index.restore(a.out)
    require(r==args and np.array_equal(q.cost,closed.cost),'snapshot')
    print('complete',args,h,'build',round(measured,5),'total',round(time.process_time()-t,4),
          resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus',type=Path)
    p.add_argument('out',type=Path)
    original(p.parse_args())

