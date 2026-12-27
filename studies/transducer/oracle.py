"""Compute immediate and conditional costs for a sample of legal code books.

This teacher does not prescribe the state predicates at inference time.
Its envelope is exact only for the listed combinations and decoder cost.
"""
from coordinates import (bits,ints,prices,optimum,base,coding,math,itertools,random,belongs,
      canonical,possibilities,Counter,lru_cache,np,require,sha,raw,Path,construct,digest)
from machines import (load,reconstruct,code as generator,time)
import argparse,sqlite3,zlib,json,resource


def code():return sha(Path(__file__).read_bytes()+generator().encode())


@lru_cache(None)
def pairs(m):
    return tuple(itertools.combinations(range(m),2))


@lru_cache(16384)
def separates(m,mask):
    return sum((int(mask>>q)^int(mask>>p))%2<<i for i,(p,q) in enumerate(pairs(m)))


def expand(m,order,extra=0):
    need=(1<<len(pairs(m)))-1
    result=[]
    for x in order:
        s=separates(m,x)
        if s&need:
            result.append(x)
            need&=~s
        elif need==0 and extra and x not in result:
            result.append(x)
            extra-=1
        if not need and not extra:break
    require(not need,'inseparable states')
    return tuple(sorted(result))


def random_bits(m,rng):
    b=(m-1).bit_length()
    xs=rng.sample(range(1<<b),m)
    return tuple(sorted(canonical(sum(((v>>j)&1)<<i for i,v in enumerate(xs)),m)
                        for j in range(b)))


def sample(m,rng,limit,custom=()):
    options=dict.fromkeys([*custom,*base(m)])
    if m<=3:return tuple(options)
    if limit<=len(options):return tuple(options)[:limit]
    masks=possibilities(m)
    for i in range(6*limit):
        if len(options)>=limit:break
        if i%4==0:choice=random_bits(m,rng)
        else:
            xs=rng.sample(masks,len(masks))
            if i%4==1:
                # Favor sparse predicates, as well as dense arbitrary cuts.
                xs.sort(key=lambda z:min(z.bit_count(),m-z.bit_count())+2*rng.random())
            choice=expand(m,xs,int(i%4==3))
        options[choice]=None
    return tuple(options)


def pullbacks(t,mask):
    targets=t.lift(mask)
    return tuple(sum(((targets>>(q*t.alphabet+a))&1)<<q for q in range(t.count))
                 for a in range(t.alphabet))


def response_code(t):
    """Coordinates exposing the next state and any current outputs."""
    if t.count<2:return ()
    wanted=[]
    for label in t.values:
        for a in range(t.alphabet):
            wanted.append(sum(((label>>(q*t.alphabet+a))&1)<<q for q in range(t.count)))
    for mask in coding(t.following,'binary'):wanted.extend(pullbacks(t,mask))
    keys=[canonical(mask,t.count) for mask in wanted]
    return expand(t.count,itertools.chain((q for q in keys if q),possibilities(t.count)))


def menus(c,limit,seed):
    rng=random.Random(seed)
    return [sample(t.count,rng,limit,custom=(response_code(t),)) for t in c.stages]+[((),)]


def algebra(c,book,steps=0):
    matrices=[prices(t,book[i],book[i+1]) for i,t in enumerate(c.stages)]
    path,best,regret=optimum(c,book,matrices=matrices,bias=steps)
    greedy=[0]
    paid=0
    now=[np.zeros(1)]
    charge=[a+d*steps for a,d in matrices]
    prev=[np.zeros(1)]
    for w in charge:
        prior=w[greedy[-1]]
        greedy.append(int(prior.argmin()))
        paid+=int(prior.min())
        now.append(prior-prior.min())
        v=(prev[-1][:,None]+w).min(0)
        prev.append(v-v.min())
    standard={k:0 for k in ('binary','gray','omit','prefix','onehot')}
    for key in standard:
        i=0
        for t,w,choices in zip(c.stages,charge,book[1:],strict=True):
            j=choices.index(coding(t.following,key))
            standard[key]+=int(w[i,j])
            i=j
    require(best<=min(paid,*standard.values()),'missed baseline')
    program=[m.index(p) for m,p in zip(book,path,strict=True)]
    forced=0
    growth=0
    inertia=0
    # Each move's immediate regret compares against all alternatives at
    # that boundary with the SAME history. Follow the optimal prefix.
    for j,mat in enumerate(charge):
        row=mat[program[j]]
        delta=int(row[program[j+1]]-row.min())
        if delta>0:
            growth+=1
            low=regret[j+1][row==row.min()].min()
            forced+=int(low>0)
            inertia+=delta
    return dict(plan=program,optimal=int(best),greedy=paid,standard=standard,
           growth=growth,forced=forced,penalty=inertia,menus=book,greedy_path=greedy,
           future=[x.astype(int).tolist() for x in regret],
           prefix=[x.astype(int).tolist() for x in prev],
           now=[x.astype(int).tolist() for x in now],
           layers=[x.tolist() for x in charge])


def spec(book,limit,seed):
    return dict(version=code(),manifest=sha(raw(book)),limit=limit,seed=seed)


def connect(path,settings=None):
    if settings:
        d=sqlite3.connect(path,timeout=120)
        d.executescript('''
            pragma journal_mode=wal;
            create table if not exists header (id int primary key, config blob);
            create table if not exists sample (fold text, idx int, digest text, data blob, cpu real, wall real,
                primary key(fold,idx),unique(digest));
        ''')
        with d:d.execute('insert or ignore into header values(0,?)',(raw(settings),))
        require(header(d)==settings,'settings')
    else:d=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    return d


def header(d):return json.loads(d.execute('select config from header where id=0').fetchone()[0])


def unpack(v):return json.loads(zlib.decompress(v))


def run(a):
    book=load(a.book)
    d=connect(a.out,spec(book,a.limit,a.seed))
    for part in a.parts:
        totals=Counter()
        for i,row in enumerate(book['parts'][part][:a.count]):
            if i%a.lanes!=a.lane:continue
            key=(part,i,row['digest'])
            q=d.execute('select data,cpu,wall from sample where fold=? and idx=? and digest=?',key).fetchone()
            if q:
                log,cpu,wall=q
                answer=unpack(log)
            else:
                tick=time.process_time()
                start=time.monotonic()
                c=reconstruct(row)
                options=menus(c,a.limit,a.seed+int(row['digest'][:16],16))
                answer=algebra(c,options)
                if i%61==0:
                    z=[v[j] for v,j in zip(options,answer['plan'],strict=True)]
                    _,detail=construct(c,z)
                    require(detail['units']==answer['optimal'],'weight drift')
                data=zlib.compress(raw(answer),3)
                cpu=time.process_time()-tick
                wall=time.monotonic()-start
                with d:d.execute('insert into sample values(?,?,?,?,?,?)',(*key,data,cpu,wall))
            stats=answer['standard']
            totals.update(n=1,cpu=cpu,wall=wall,base=stats['binary'],fixed=min(stats.values()),
                cost=answer['optimal'],short=answer['greedy'],grows=answer['growth'],forced=answer['forced'],
                above=answer['penalty'],benefit=int(answer['greedy']>answer['optimal']),
                options=sum(map(len,answer['menus'])))
            if totals['n'] in (1,2,8) or totals['n']%100==0:print(part,i,dict(totals),flush=True)
        print(part,'done',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--parts',nargs='+',choices=['train','selection'],default=['selection','train'])
    for k,v in dict(limit=32,seed=439,lanes=1,lane=0,count=10000).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(a.count>=1 and 6<=a.limit<=256 and 0<=a.lane<a.lanes,'parameters')
    run(a)
