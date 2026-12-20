"""Factor many products at once using shared marginals.

A bit in a column means that one particular demand needs that signal.
Joining two columns extracts their common AND for every intersecting
demand. Replace AND by XOR to get a different associative semigroup.
The teacher is exact over *maximal* contractions, a subset of Boolean
circuits. Each training family is assigned before generating examples.
"""
from functools import lru_cache
from itertools import combinations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,random,sys,sqlite3,math,time,resource,argparse
ROOT=Path(__file__).resolve().parents[1]
FOLDS={'fit':('motif','independent','tile','noise'),
       'dev':('staircase','junction'),
       'mixed':('interval','decompose','stride')}

def bits(x):
    while x:
        b=x&-x
        yield b.bit_length()-1
        x^=b

def reduce_pair(state,i,j,part):
    a,b=state[i],state[j]
    if not (0<=i<j<len(state) and part==a&b and part.bit_count()>=2):
        raise ValueError('illegal factor')
    result=[x for k,x in enumerate(state) if k not in (i,j)]
    result.extend(c for c in (part,a^part,b^part) if c.bit_count()>=2)
    return tuple(sorted(result))

def moves(state):
    for i,j in combinations(range(len(state)),2):
        part=state[i]&state[j]
        if part.bit_count()>=2:yield i,j,part

class Overflow(Exception):pass

def oracle(original,budget=4000):
    """Exact future savings for every first move in the stated grammar."""
    count=0
    @lru_cache(None)
    def solve(state):
        nonlocal count
        count+=1
        if count>budget:raise Overflow
        best=0
        # Repeated columns induce symmetric children. Merge equivalent
        # branches only after enumerating all first actions at the root.
        seen=set()
        for i,j,p in moves(state):
            if (state[i],state[j]) in seen:continue
            seen.add((state[i],state[j]))
            best=max(best,p.bit_count()-1+solve(reduce_pair(state,i,j,p)))
        return best
    try:
        return [p.bit_count()-1+solve(reduce_pair(original,i,j,p)) for i,j,p in moves(original)],count
    finally:solve.cache_clear()

@lru_cache(None)
def library():
    import ctypes as ct
    lib=ct.CDLL(str(Path(__file__).with_name('oracle.so')))
    lib.factor.restype=ct.c_int
    lib.factor.argtypes=[ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    return lib

def native(state,budget):
    import ctypes as ct
    if not state:return [],0
    if max(state)>=1<<32 or min(state)<0 or len(state)>48:raise ValueError('column count')
    cap=len(state)*(len(state)-1)//2
    out=(ct.c_int*cap)()
    count=ct.c_int()
    n=library().factor(len(state),(ct.c_uint32*len(state))(*state),budget,cap,out,ct.byref(count))
    if n==-2:raise Overflow
    if n<0:raise ArithmeticError('native factor')
    return list(out[:n]),count.value

def greedy(state):
    total=0
    while True:
        opts=list(moves(state))
        if not opts:return total
        i,j,p=max(opts,key=lambda q:q[2].bit_count())
        total+=p.bit_count()-1
        state=reduce_pair(state,i,j,p)

def signature(state):
    """Conservative permutation-invariant duplicate filter.

    Color refinement can coalesce distinct graphs. In that case we keep
    only the first one. Reordering either vertex set preserves this key.
    """
    rows={}
    for i,col in enumerate(state):
        for a in bits(col):rows[a]=rows.get(a,0)|(1<<i)
    left=[tuple(bits(x)) for x in rows.values()]
    right=[tuple(j for j,a in enumerate(left) if i in a) for i in range(len(state))]
    colors=[0]*len(left);other=[0]*len(right)
    seq=[]
    for _ in range(6):
        features=[(x,tuple(sorted(other[k] for k in side))) for x,side in zip(colors,left,strict=True)]
        unique=sorted(set(features))
        ids={v:i for i,v in enumerate(unique)}
        seq.append((unique,sorted(ids[v] for v in features)))
        colors,other=other,[ids[t] for t in features]
        left,right=right,left
    return sha256(str(seq).encode()).hexdigest()

def draw(kind,k):
    if not any(kind in modes for modes in FOLDS.values()):raise ValueError('family')
    r=random.Random('Trace-RTL/shared-products/v1/'+kind+'/'+str(k))
    n=r.randrange(6,14)
    m=r.randrange(5,12)
    degree=r.randrange(3,min(n,7))
    axes=list(range(n))
    def choose(d=degree):return set(r.sample(axes,d))
    def flip(row,changes=1):
        for _ in range(changes):
            if len(row)>=2:row.discard(r.choice(sorted(row)))
            if len(row)<n:row.add(r.choice(sorted(set(axes)-row)))
        return row
    rows=[]
    if kind=='independent':
        rows=[choose(r.randint(max(2,degree-1),degree+1)) for _ in range(m)]
    if kind=='motif':
        base=[choose(r.randrange(2,degree+1)) for _ in range(r.randrange(2,5))]
        rows=[set(r.choice(base))|choose(r.randrange(1,4)) for _ in range(m)]
    if kind=='tile':
        parts=[set(axes[i:i+2]) for i in range(0,n,2)]
        rows=[flip(set().union(*r.sample(parts,r.randint(1,3))),r.randint(0,2)) for _ in range(m)]
    if kind=='noise':
        roots=[choose() for _ in range(r.randrange(2,5))]
        rows=[flip(set(r.choice(roots)),r.randrange(1,4)) for _ in range(m)]
    if kind=='staircase':
        rows=[set(axes[:r.randint(2,n-1)])-choose(2)|choose(1) for _ in range(m)]
    if kind=='junction':
        groups=[set(axes[::2]),set(axes[1::2])]
        rows=[set(r.sample(sorted(r.choice(groups)),2))|choose(r.randrange(1,5)) for _ in range(m)]
    if kind=='interval':
        for _ in range(m):
            i=r.randrange(n-2)
            rows.append(set(axes[i:r.randrange(i+2,n+1)])|choose(r.randint(0,2)))
    if kind=='decompose':
        # Complementary selection literals in a partially decoded field.
        rows=[{i*2+r.randrange(2) for i in range(n//2) if r.random()<.82} for _ in range(m)]
    if kind=='stride':
        base=choose()
        stride=r.choice([1,2,3])
        rows=[{(i*stride+j)%n for j in base}|choose(r.randint(0,1)) for i in range(m)]
    clean=sorted(set(tuple(sorted(x)) for x in rows if len(x)>=2))
    cols=[sum((a in row)<<i for i,row in enumerate(clean)) for a in axes]
    return tuple(sorted(x for x in cols if x.bit_count()>=2))

def token():
    return sha256(Path(__file__).read_bytes()+Path(__file__).with_name('oracle.cpp').read_bytes()).hexdigest()

def load(db):
    return [(t,k,s,tuple(json.loads(x)),json.loads(y)) for t,k,s,x,y in
            db.execute('select fold,family,tag,columns,savings from samples order by family,seed')]

def build(path,per=1500,budget=4000):
    db=sqlite3.connect(path)
    db.executescript('''
    create table if not exists info(code text, trials int, budget int);
    create table if not exists samples(fold text, family text,seed int, tag text primary key,columns text,
      savings text,reference int,possible int,trap int,states int);
    create table if not exists done(family text,lo int,hi int,stats text,cpu real,wall real);
    ''')
    key=(token(),per,budget)
    row=db.execute('select * from info').fetchone()
    if not row:db.execute('insert into info values(?,?,?)',key);db.commit()
    elif row!=key:raise ValueError('cache mismatch')
    # Precedence for independent test families over training.
    for fold in ('mixed','dev','fit'):
        for family in FOLDS[fold]:
            for lo in range(0,per,100):
                hi=min(lo+100,per)
                if db.execute('select 1 from done where family=? and lo=? and hi=?',(family,lo,hi)).fetchone():continue
                t=time.process_time();w=time.monotonic()
                stat=Counter()
                with db:
                    for seed in range(lo,hi):
                        state=draw(family,seed)
                        act=list(moves(state))
                        if len(act)<2:stat['simple']+=1;continue
                        dig=signature(state)
                        if db.execute('select 1 from samples where tag=?',(dig,)).fetchone():
                            stat['seen']+=1;continue
                        try:values,steps=native(state,budget)
                        except Overflow:stat['overflow']+=1;continue
                        ref=greedy(state)
                        best=max(values)
                        scores=[p.bit_count()-1 for _,_,p in act]
                        forced=int(max(v for z,v in zip(scores,values,strict=True) if z==max(scores))<best)
                        if ref>best:raise ArithmeticError('bound')
                        stat.update(stored=1,choices=len(act),decisive=int(min(values)<best),
                                    strict=forced,improved=int(ref<best),states=steps)
                        db.execute('insert into samples values(?,?,?,?,?,?,?,?,?,?)',
                                   (fold,family,seed,dig,json.dumps(state),json.dumps(values),ref,best,forced,steps))
                    db.execute('insert into done values(?,?,?,?,?,?)',
                               (family,lo,hi,json.dumps(stat),time.process_time()-t,time.monotonic()-w))
                if hi==per or hi%500==0:
                    summary=db.execute('select count(*),sum(reference),sum(possible),sum(trap),sum(states) from samples where family=?',(family,)).fetchone()
                    print(family,hi,summary,round(time.process_time(),3),flush=True)
    print('finished',db.execute('select count(*),sum(cpu),sum(wall) from done').fetchone(),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--per',type=int,default=1500)
    p.add_argument('--budget',type=int,default=4000)
    args=p.parse_args()
    build(args.path,args.per,args.budget)
