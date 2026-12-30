"""Can a broken cell unlock a cheaper instruction family after a repair?

Each seed is a programmable cell. The first edit may even break
addition or subtraction. A terminal reward counts savings only for
complete instruction sets still supported after the second edit,
strictly beyond the bank AND all one-edit solutions from the seed.

This experiment uses synthetic fitting circuitry. The internal split
holds out skeletons of seed programs. It is not a processor test.
"""
from lattice import (raw,json,gzip,zlib,sha,time,resource,Path,Counter,torch,argparse,sqlite3,
    np,Index,fee,key_for,transform,need,envelope,code as library,require,unpack,HERE,array)
from capabilities import Batch
import hashlib
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+library().encode())


def skeleton(w):
    # Ignore operand swaps, control IDs, phases, gate numbering and
    # commutative order. This coarse grouping may merge distinct cells.
    wire=['0','a','a','s']+['p']*w[0]
    for t in range(4,len(w),4):
        k,x,y,z=w[t:t+4]
        values=[wire[v>>1] for v in (x,y,z)]
        arg=values if k==2 else sorted(values[:2])
        wire.append(sha(raw([k,*arg])))
    return sha(raw([wire[v>>1] for v in w[2:4]]))


def front(table,seed):
    labels=table.labels()
    pool={}
    for k,(key,i) in sorted(table.books.items()):
        s=skeleton(key)
        group=int(s[:8],16)%10
        split=0 if group<7 else 1 if group<9 else 2
        priority=(int(labels[k]!=table.cost[k]),int(table.cost[k]-labels[k]))
        number=sha(raw([seed,k,key.hex(),i]))
        # One orientation per stored circuit. The cap below also avoids
        # training exclusively on heavily overrepresented skeletons.
        pool.setdefault(s,{}).setdefault(key,[]).append((priority,number,k,split))
    rows=[[],[],[]]
    for s,items in sorted(pool.items()):
        options=sorted(min(v) for v in items.values())
        for j,(priority,number,k,g) in enumerate(options[:4]):
            rows[g].append(((j,priority[0],number),dict(family=s,mask=k,fit=g,
                               optimal=not priority[0],key=transform(*table.books[k]).hex())))
    return [[v for q,v in sorted(r)] for r in rows]


@dataclass
class Potential:
    flag:int
    price:object
    base:object
    lut:object
    maximal:int

    @classmethod
    def make(cls,index,seed=None):
        # Dense zeta transform on the 18 unconstrained instruction bits.
        # Cache suffix sums only where they are nonlinear functions of
        # the proposed fee. Below the minimum an affine extension is exact.
        forced=need(index.rules)
        require(len(index.cost)==1<<20 and forced==1536,'profile packing')
        price=index.cost.copy()
        if seed is not None:np.minimum.at(price,seed.masks[:,0],fee(seed.meta))
        best=envelope(price)//1024
        full=best.reshape(-1,4,512)[:,3,:].reshape(-1)
        lo,hi=int(full.min()),int(full.max())
        require(0<=lo<=hi<=64,'unpriced instruction set')
        stacks=np.arange(lo,hi+1,dtype=np.int32)[:,None]
        curves=np.maximum(0,full[None,:]-stacks)
        for j in range(18):
            v=curves.reshape(-1,2,1<<j)
            v[:,1]+=v[:,0]
        offsets=np.left_shift(np.int32(1),np.bitwise_count(np.arange(1<<18,dtype=np.uint32)))
        return cls(forced,best,lo,(curves,offsets),hi)

    def gain(self,mask,charge):
        curves,offsets=self.lut
        p=(mask&511)|((mask>>2)&~511) if mask.dtype.kind=='i' else (mask&511)|((mask>>11)<<9)
        low=np.maximum(self.base-charge,0)
        rewards=curves[np.clip(charge-self.base,0,self.maximal-self.base),p]+low*offsets[p]
        rewards[mask&self.flag!=self.flag]=0
        return rewards

    def verify(self,tests,rng):
        for _ in range(tests):
            k=int(rng.integers(0,1<<20))|self.flag
            u=int(rng.integers(10,50))
            expected=0
            subset=k^self.flag
            i=subset
            while True:
                expected+=max(0,int(self.price[self.flag|i])-u)
                if not i:break
                i=(i-1)&subset
            p=self.gain(np.array([k],np.uint64),np.array([u],np.int32))
            require(int(p[0])==expected,'wrong exact gain')


def salience(x,scale):
    p=x.masks.astype(np.int32)
    f=fee(x.meta)//1024
    complete=np.bitwise_count(p).astype(np.int32)
    mandatory=np.bitwise_count(p&scale.flag).astype(np.int32)
    missing=2-mandatory
    correct=p[:,0]|scale.flag
    headroom=scale.price[correct]-f
    grade=complete@np.array([1.4,.5,.2,.1])
    merit=np.log1p(scale.gain(correct,f-6).astype(np.float64))
    optimistic=np.log1p(scale.gain(p[:,1]|scale.flag,f-3).astype(np.float64))
    escapes=missing@np.array([2.5,2.,1.,1.])
    explore=grade+np.minimum(6,headroom)-escapes
    return np.column_stack([explore,merit-escapes,.6*merit+.4*optimistic-.5*escapes,
                            grade-escapes,-np.maximum(-12,f-39)-2*escapes])


def sample(x,scale,k,rng):
    score=salience(x,scale)
    f=fee(x.meta)//1024
    m=x.masks[:,0]
    lost=m&scale.flag!=scale.flag
    expensive=f>=scale.maximal
    # Heterogeneous support covers illegal, expensive, and immediately
    # feasible edits. Include the maxima of the analytic priors.
    keep=[]
    used=np.zeros(len(x),bool)
    def take(n,v,valid):
        js=np.flatnonzero(valid&~used)
        ix=js[np.argsort(-v[js],kind='stable')[:n]]
        used[ix]=True
        keep.extend(ix.tolist())
    for j in range(score.shape[1]):take(1,score[:,j],True)
    for v,n,mask,d in [(0,.125,~lost,2.),(1,.125,~lost,2.),
                       (0,.125,lost,2.),(2,.125,lost,1.6),(4,.125,lost,3.),
                       (3,.125,expensive,2.)]:
        take(round(k*n),score[:,v]+d*rng.gumbel(size=len(x)),mask)
    take(max(k-len(keep),0),rng.random(len(x)),True)
    require(len(keep)>=k,'not enough candidates')
    return np.asarray(keep[:k],np.int32)


def winners(x,scale,count):
    mask=x.masks[:,0]
    f=fee(x.meta)//1024
    ix=np.flatnonzero((mask&scale.flag==scale.flag)&(f<scale.price[mask]))
    if not len(ix):return 0,0,[]
    charge=f[ix]
    margin=scale.price[mask[ix]]-charge
    gain=scale.gain(mask[ix],charge)
    require(np.all(gain>0),'missing improvement')
    order=np.lexsort((ix,-margin,-gain))
    seen=set()
    best=[]
    for j in order:
        i=ix[j]
        m=int(mask[i])
        if m in seen:continue
        seen.add(m)
        best.append([int(gain[j]),int(margin[j]),m,int(f[i]),key_for(x.acts[i]).hex()])
        if len(best)>=count:break
    return len(ix),int(margin.max()),best


def capture(index,base,item,n,tests):
    t=time.process_time()
    key=bytes.fromhex(item['key'])
    seed=int(sha(key)[:12],16)
    rng=np.random.default_rng(seed)
    full=index.rules.expand(key,31,16384)
    _,_,direct=winners(full,base,6)
    scale=Potential.make(index,full)
    if tests:scale.verify(8,rng)
    choose=sample(full,scale,n,rng)
    values=full.take(choose)
    row=dict(parent=item,actions=len(full),direct=direct,decisions=[])
    total=0
    for j in range(n):
        changed=key_for(values.acts[j])
        x=index.rules.expand(changed,31,16384)
        total+=len(x)
        good,margin,found=winners(x,scale,6)
        row['decisions'].append(dict(at=int(choose[j]),key=changed.hex(),profile=values.masks[j].tolist(),
            entry=values.meta[j].tolist(),n=len(x),valid=int((x.masks[:,0]&scale.flag==scale.flag).sum()),
            good=good,margin=margin,found=found))
    row.update(children=total,cpu=round(time.process_time()-t,7))
    return row


def read(db,i):
    x=db.execute('select record from paths where idx=?',(i,)).fetchone()
    if x:return json.loads(zlib.decompress(x[0]))


def metrics(row,mandatory=1536):
    h=Counter(n=1,children=row['children'],actions=row['actions'],cost=row['cpu'])
    gains=[0]
    for decision in row['decisions']:
        good=bool(decision['good'])
        lost=decision['profile'][0]&mandatory!=mandatory
        more=decision['entry'][0]>sum((3,6,7)[k] for k in bytes.fromhex(row['parent']['key'])[4::4])
        h.update(decisions=1,saved=int(good),broken=int(lost),fixed=int(lost and good),
                 raised=int(more),delayed=int(more and good))
        if good:gains.append(decision['found'][0][0])
    h.update(solvable=int(len(gains)>1),total=max(gains))
    return h


def run(a):
    torch.set_num_threads(1)
    t=time.process_time()
    index,source=Index.restore(a.index)
    banks=front(index,a.seed)
    print('families',[(len(g),len(set(x['family'] for x in g)),sum(x['optimal'] for x in g)) for g in banks],
          [sha(raw(g)) for g in banks],flush=True)
    require(0<=a.shard<a.workers and 16<=a.draws<=512,'sampling')
    base=Potential.make(index)
    base.verify(128,np.random.default_rng(a.seed))
    cfg=dict(code=code(),index=sha(a.index.read_bytes()),seed=a.seed,draws=a.draws,
             bank=sha(raw(banks)),kind='internal')
    db=sqlite3.connect(a.output,timeout=120)
    db.executescript('create table if not exists cfg(id integer primary key,value blob);'
          'create table if not exists paths(idx integer primary key,record blob);')
    with db:db.execute('insert or ignore into cfg values(1,?)',(raw(cfg),))
    require(db.execute('select value from cfg').fetchone()[0]==raw(cfg),'changed training')
    print('start',cfg,a.shard,a.workers,round(time.process_time()-t,3),flush=True)
    counts=Counter()
    for split,n in enumerate((a.train,a.dev)):
        require(n<=len(banks[split]),'not enough families')
        for j in range(a.shard,n,a.workers):
            idx=split*10000+j
            old=read(db,idx)
            if old:row=old
            else:
                row=capture(index,base,banks[split][j],a.draws,not counts['n'])
                with db:db.execute('insert into paths values(?,?)',(idx,zlib.compress(raw(row),1)))
            counts.update(metrics(row))
            if counts['n']<=3 or counts['n']%8==0 or j+a.workers>=n:
                print('row',idx,dict(counts),round(time.process_time()-t,2),resource.getrusage(0).ru_maxrss,flush=True)
    print('done',dict(counts),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('index','output'):p.add_argument(k,type=Path)
    for k,v in dict(train=512,dev=96,workers=1,shard=0,seed=9119,draws=96).items():
        p.add_argument('--'+k,type=int,default=v)
    return p


if __name__=='__main__':run(parser().parse_args())
