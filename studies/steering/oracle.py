"""A subset dynamic program and independent exact enumeration for small cases.

For axial cuts, columns in a residual schedule are equal (or opposite)
exactly when their tuples over already retired controls have this relation.
Order within the retired coordinates thus cannot change the next signed
equality partition. Literal phase is anchored to the all-zero assignment
of the retired bits. The local cost depends only on this partition and
literals 0 and 1. This yields a minimum for the additive estimate, with no
optimality guarantee under cell mapping. We also try every legal first-step
recoding, each with its own axial continuation.
"""
from factors import expand,plain,signature,canonical,path,DIM
from routing import actions,bitlist,check,np,sha,raw,Path,lru_cache
from tablegen import read,restore
import argparse
import json
import sqlite3
import time
import zlib


def revision():
    return sha(Path(__file__).read_bytes()+signature().encode())


@lru_cache(4096)
def next_mask(active,cut):
    ids=bitlist(active,active.bit_length())
    return sum(1<<v for j,v in enumerate(ids) if not cut>>j&1)


class DP:
    def __init__(self,data,audit=False):
        self.full=len(data)-1
        self.table={0:(0.,())}
        self.seen={}
        self.audit=audit
        self.examples={}
        self.options=None
        self.work=0
        self.best=self.visit(self.full,data)

    def visit(self,mask,data):
        if self.audit:
            ids=canonical(data)
            check(ids==self.seen.setdefault(mask,ids),'not a quotient')
        if mask in self.table:return self.table[mask]
        n=mask.bit_count()
        branches=expand(data,plain(n))
        self.work+=len(branches.moves)
        costs=[]
        for step,x,y in zip(branches.moves,branches.x,branches.children,strict=True):
            cost,suffix=self.visit(next_mask(mask,step[0]),y)
            costs.append((float(x[0])+cost,(step,)+suffix))
        ans=min(costs)
        self.table[mask]=ans
        if self.full==mask:self.options=costs
        if n>=2:self.examples[mask]=(branches.x,np.array([a for a,p in costs],np.float32))
        return ans


def trace(data,lift=True,audit=False):
    """Return one best axial completion of each distinct first action."""
    dp=DP(data,audit)
    work=dp.work
    n=dp.full.bit_count()
    costs=iter(dp.options)
    if not lift or n==1:return dp.options,dp.examples,work
    tree=expand(data)
    work+=len(tree.moves)
    solutions=[]
    for a,x,child in zip(tree.moves,tree.x,tree.children,strict=True):
        if not a[1]:
            solutions.append(next(costs))
            continue
        other=DP(child,audit)
        work+=other.work
        cost,suffix=other.best
        solutions.append((float(x[0])+cost,(a,)+suffix))
    dp.examples[dp.full]=(tree.x,np.array([a for a,p in solutions],np.float32))
    return solutions,dp.examples,work


def greedy(rows,lift=True):
    plan=[]
    cost=0
    while len(rows)>1:
        n=len(rows).bit_length()-1
        opts=expand(rows,None if lift else plain(n))
        # Estimate future cost from distinct residual data and support.
        def estimate(j):
            v=opts.x[j]
            h,w=opts.children[j].shape
            potential=(v[31]*h-1)*w
            minimum=v[38]*(h.bit_length()-1)*w
            return v[0]+5.0*max(potential,minimum)
        idx=min(range(len(opts.moves)),key=estimate)
        plan.append(opts.moves[idx])
        cost+=float(opts.x[idx,0])
        rows=opts.children[idx]
    return cost,tuple(plan)


def schedules(n,first=True):
    """Enumerate all admissible first moves and axial continuations."""
    if n==0:
        yield ()
        return
    for a in actions(n) if first else plain(n):
        for suffix in schedules(n-a[0].bit_count(),False):yield (a,)+suffix


def check_oracle():
    from tablegen import create,FAMILIES
    from routing import emit,verify
    import random
    begin=time.process_time()
    paths=count=costed=0
    rng=random.Random(2046)
    for i in range(4):
        for family in FAMILIES['train']:
            t=create(family,i)
            if not t:continue
            if t.selectors>5:continue
            solutions,examples,work=trace(t.data,True,True)
            for score,plan in solutions:
                check(path(t,plan)[:,0].sum()==score,'cost does not replay')
                verify(t,emit(t,plan))
                costed+=1
            if t.selectors<=4:
                best={}
                for schedule in schedules(t.selectors):
                    price=float(path(t,schedule)[:,0].sum())
                    best[schedule[0]]=min(best.get(schedule[0],float('inf')),price)
                    paths+=1
                check(best=={s[0]:c for c,s in solutions},'local minima')
            count+=1
            # Renaming data and permuting the lanes should not affect price.
            order=list(range(t.width))
            rng.shuffle(order)
            repl=[0]+rng.sample(range(1,t.inputs+1),t.inputs)
            a=t.data[:,order]
            new=2*np.asarray(repl,np.int32)[a>>1]+(a&1)
            check(DP(new).best==DP(t.data).best,'permutation')
    print('independent',count,paths,costed,time.process_time()-begin)


def examples(item):
    x=np.frombuffer(zlib.decompress(item[0]),'<f4').reshape(-1,DIM+1)
    sizes,proposals=json.loads(zlib.decompress(item[1]))
    check(sum(sizes)==len(x),'record length')
    for row in np.split(x,np.cumsum(sizes)[:-1]):
        yield row[:,:DIM],row[:,DIM]


def plans(item):
    return [(v,tuple(map(tuple,s))) for v,s in json.loads(zlib.decompress(item[1]))[1]]


def generate(t):
    start=time.process_time()
    candidates,contexts,work=trace(t.data)
    sizes=[]
    demo=[]
    for mask in sorted(contexts,reverse=True):
        x,y=contexts[mask]
        sizes.append(len(x))
        demo.append(np.column_stack((x,y)))
    a=zlib.compress(np.concatenate(demo).astype('<f4',copy=False).tobytes(),3)
    b=zlib.compress(raw([sizes,candidates]),4)
    return a,b,len(demo),sum(sizes),work,time.process_time()-start


def db_open(path,book,write=False):
    db=sqlite3.connect('file:'+path.resolve().as_posix()+('' if write else '?mode=ro'),uri=True,timeout=180)
    cfg=raw(dict(version=revision(),book=sha(raw(book))))
    if write:
        db.execute("pragma journal_mode=wal")
        db.execute('create table if not exists config (id integer primary key, body blob)')
        db.execute('create table if not exists labels (id text primary key, part text, idx integer, items blob,'
                   'solutions blob, states integer, actions integer, visits integer, cpu real)')
        with db:db.execute('insert or ignore into config values(0,?)',(cfg,))
    check(db.execute('select body from config where id=0').fetchone()[0]==cfg,'version mismatch')
    return db


def lookup(db,rec):
    return db.execute('select items,solutions from labels where id=?',(rec['hash'],)).fetchone()


def collect(a):
    book=read(a.book)
    db=db_open(a.db,book,True)
    check(0<=a.lane<a.lanes,'lane')
    start=time.monotonic()
    cpu=time.process_time()
    count=total=steps=0
    for part in ['selection','train']:
        for idx,row in enumerate(book['parts'][part][:a.limit]):
            if idx%a.lanes!=a.lane or lookup(db,row):continue
            t=restore(row)
            item=generate(t)
            if count<5:
                check(min(plans(item))[0]==min(next(examples(item))[1]),'serialization')
            with db:db.execute('insert into labels values(?,?,?,?,?,?,?,?,?)',(row['hash'],part,idx,*item))
            count+=1
            total+=item[2]
            steps+=item[4]
            if count<=6 or not count%40:
                print(part,idx,count,total,steps,round(time.process_time()-cpu,2),round(time.monotonic()-start,2),flush=True)
    print('ok',count,total,steps,round(time.process_time()-cpu,2),round(time.monotonic()-start,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path,nargs='?')
    p.add_argument('db',type=Path,nargs='?')
    p.add_argument('--limit',type=int,default=1<<20)
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:check_oracle()
    else:collect(a)
