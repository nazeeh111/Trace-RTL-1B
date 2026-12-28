"""Relational observations for a policy that writes gates.

It gets whole-mode obligations, scalar-control frequencies and a legal
action mask. The mask tests existence only. It never calls the cost
oracle or emits an AIG for proposed actions. The independent C++ search
resolves the remaining joint constraints once the model elects to stop.
"""
from program import (Task,Relation,GATES,transitions,library,restore,load,STYLES,Path,
    sha,raw,require,np,Counter,time,cpu,random,resource,argparse,json,lru_cache,
    target,db_open,zlib,code as kernels)
from rollout import options
from dataclasses import dataclass
from itertools import product


def code():return sha(Path(__file__).read_bytes()+kernels().encode())


STOP=len(GATES)
WIDTH=6
COUNT=STOP+1


@lru_cache(None)
def table():
    # A candidate is satisfiable iff some legal four-row predecessor
    # box exists per mode. Test its intersection with the gate's image.
    y,n,_=transitions()
    out=np.zeros((STOP,2),np.uint32)
    for g in range(STOP):
        for j in range(n[g]):
            for a,b in product(range(4),range(8)):
                if y[g,j,a,1<<b]:out[g,j]|=np.uint32(1<<(8*a+b))
    return out


def nonempty(x):
    # Check four separate bytes in uint32 without cross-byte borrow.
    v=x|(x>>np.uint32(4))
    v|=v>>np.uint32(2)
    v|=v>>np.uint32(1)
    return (v&np.uint32(0x01010101))==np.uint32(0x01010101)


def legal(rows,n):
    # Rows are flattened (mode, box). The first surviving box suffices
    # for any particular mode. Two scalar settings are alternatives.
    vals,ind=rows
    alive=nonempty(table()[:,:,None]&vals)
    some=np.logical_or.reduceat(alive[:,0]|alive[:,1],ind,axis=1)
    require(some.shape==(STOP,n),'modes')
    return np.r_[some.all(1),True]


def domain(task):
    ok=task.spec!=0
    return task.spec[ok],np.cumsum(ok.sum(1)) - ok.sum(1)


def extend(rows,k):
    values,ind=rows
    q=transitions()[0][k,:GATES[k].alternatives]
    words=np.zeros((len(values),len(q)),np.uint32)
    for x in range(4):
        one=q[:,x,(values>>(8*x))&255].T.astype(np.uint32)
        words|=one<<(8*x)
    valid=nonempty(words)
    by=np.add.reduceat(valid.sum(1),ind)
    require(by.min()>0,'infeasible edit')
    return words[valid],np.cumsum(by)-by


def controls(rel):
    # Bit frequencies, number of runs on each cube edge and support
    # counts help account for the area of implementing shared scalars.
    m=rel.m
    bits=np.arange(1<<m)
    v=np.asarray(rel.indices)
    used=(np.arange(rel.n)[:,None]==v[None,:])
    diff=np.stack([np.mean(used!=used[:,bits^(1<<i)],1) for i in range(m)],1)
    xyz=np.stack((used.mean(1),diff.mean(1),diff.max(1),diff.min(1),(diff>0).mean(1)),1)
    return np.clip(np.rint(xyz*255),0,255).astype(np.uint8)


@lru_cache(1)
def project():
    # Truth table of marginal don't-care masks. Each projection is
    # formed *inside* a complete box, then unioned across alternatives.
    masks=np.arange(256)
    a=np.zeros((3,4,256),np.uint16)
    for i,x in product(range(3),range(4)):
        for j in range(16):
            test=sum(1<<k for k in range(8) if (k>>i&1)==(j>>x&1))
            a[i,x]|=np.where((masks&test)!=0,1<<j,0).astype(np.uint16)
    return a


def sensor(rows,freq):
    values,idx=rows
    # Mark every supported bit triple, plus the fraction of alternatives
    # in which it is permitted. Joint logic is enforced by legal().
    masks=((values[:,None]>>(np.arange(32,dtype=np.uint32)))&1).astype(np.int32)
    counts=np.diff(np.r_[idx,len(values)])
    votes=np.add.reduceat(masks,idx,axis=0)
    cols=[255*(votes!=0),np.rint(255*votes/counts[:,None])]
    b=project()
    for i in range(3):
        truth=np.full(len(values),65535,np.uint16)
        for x in range(4):truth&=b[i,x,(values>>(8*x))&255]
        var=np.bitwise_or.reduceat(truth,idx)
        cols.append(255*((var[:,None]>>np.arange(16))&1))
    q=np.concatenate(cols+[freq],1)
    require(q.shape==(len(idx),117),'shape')
    return q.astype(np.uint8)


@dataclass
class Input:
    signals:object
    valid:object
    history:tuple
    context:object


class Analyzer:
    def __init__(self,task,width):
        self.task=task
        self.width=width
        self.start=domain(task)
        self.stats=controls(task.rel)
        self.cache={():self.start}
        self.sent={}

    def read(self,path):
        if path not in self.cache:self.cache[path]=extend(self.read(path[:-1]),path[-1])
        return self.cache[path]

    def observe(self,path):
        path=tuple(path)
        require(len(path)<=WIDTH,'maximum horizon')
        if path not in self.sent:
            q=self.read(path)
            r=self.task.rel
            z=np.array([self.width/32,r.m/5,r.n/10,len(path)/WIDTH,
                        *(float(r.style==k) for k in STYLES)],np.float32)
            self.sent[path]=Input(sensor(q,self.stats),legal(q,r.n),path,z)
        return self.sent[path]


def test(a):
    lib=library()
    book=load(a.book)
    rng=random.Random(5081)
    t=cpu()
    totals=Counter()
    for i,r in enumerate(book['parts']['train'][:a.end]):
        q=Relation(restore(r),options(r))
        task=Task(q,lib)
        w=Analyzer(task,r['width'])
        p=()
        for j in range(WIDTH):
            tick=cpu()
            obs=w.observe(p)
            incremental=cpu()-tick
            rows,_=task.run([p+(k,) for k in range(STOP)]+[p])
            check=rows[:,0]>=0
            require(np.array_equal(check,obs.valid),'legal action mismatch')
            totals.update(states=1,actions=COUNT,legal=int(check.sum()),cpu=incremental)
            p=p+(int(rng.choice(np.flatnonzero(obs.valid[:-1]))),)
        if i==0 or (i+1)%32==0:print(i,dict(totals),cpu()-t,flush=True)
    print('end',dict(totals),cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--end',type=int,default=128)
    test(p.parse_args())
