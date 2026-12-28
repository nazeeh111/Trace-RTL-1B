"""Classical codes built from persistent and changing predicates.

Use co-occurrence at an input boundary to recover components whose
identity may be carried across bits by an unmodified wire. Inside
components, allow either separate local predicates or one signal
shared by several components, potentially with opposite polarities.
"""
from relational import (norm,legal,full,total,remaining,separates_pairs,matrix,construct,
        raw,sha,require,time,Path,lru_cache,itertools,random,math,Chain,Counter,np,digest)
from buses import load,reconstruct,code as parents
from oracle import sample,response_code
from coordinates import optimum
import sqlite3,gzip,json,zlib,resource,argparse


def code():return sha(Path(__file__).read_bytes()+parents().encode())


def group(m,edges):
    masks=[1<<i for i in range(m)]
    for z in edges:
        if not z:continue
        a=[v for v in masks if v&z]
        if len(a)<=1:continue
        masks=[v for v in masks if not v&z]+[sum(a)]
    return tuple(sorted(masks))


def split(chain,i):
    m=chain.sizes[i]
    if m==1:return (1,),(1,)
    left,right=chain.stages[i-1:i+1]
    a=left.alphabet
    joins=[sum(1<<v for v in set(left.destinations[k:k+a])) for k in range(0,left.rows,a)]
    together={}
    for j,k in enumerate(right.destinations):
        together[k]=together.get(k,0)|(1<<(j//right.alphabet))
    f=group(m,joins)
    b=group(m,together.values())
    return f,b


@lru_cache(512)
def island(block):
    """Predicates separating the co-occurring local states."""
    multi=[v for v in block if v.bit_count()>=2]
    if not multi:return ((),)
    # Local code within every dynamic island.
    bases=[]
    for mask in multi:
        ids=[1<<j for j in range(mask.bit_length()) if mask>>j&1]
        def translate(v):return sum(x for j,x in enumerate(ids) if v>>j&1)
        terms=tuple(norm(translate(z),translate(o)) for z,o in full(len(ids)))
        bases.append(terms)
    alone=tuple(sorted(itertools.chain.from_iterable(bases)))
    if len(multi)<2 or len(alone)>10:return (alone,)
    out={alone:None}
    for pattern in range(1<<min(len(multi)-1,6)):
        result=[]
        for k in range(max(map(len,bases))):
            z=o=0
            for j,base in enumerate(bases):
                if k>=len(base):continue
                a,b=base[k]
                if (pattern<<1)>>j&1:a,b=b,a
                z|=a
                o|=b
            result.append(norm(z,o))
        out[tuple(sorted(result))]=None
    return tuple(out)


KINDS=('binary','gray','omit','onehot','prefix')


@lru_cache(2048)
def derivations(block):
    """Each code is disjoint by construction. Verify it anyway."""
    m=sum(b.bit_count() for b in block)
    def unfold(mask):return sum(x for i,x in enumerate(block) if mask>>i&1)
    controls=[]
    for k in KINDS:
        signals=tuple(sorted(norm(unfold(z),unfold(o)) for z,o in full(len(block),k)))
        if signals not in controls:controls.append(signals)
    return tuple(dict.fromkeys(tuple(sorted(c+d)) for c in controls for d in island(block)))


def completed(m,words,orientation=0):
    allstates=(1<<m)-1
    result=[]
    for j,(z,o) in enumerate(words):
        extra=allstates^(z|o)
        if orientation>>j&1:o|=extra
        else:z|=extra
        result.append(norm(z,o))
    return tuple(sorted(set(result)))


def standard(c,i):
    m=c.sizes[i]
    if m==1:return ((),)
    response=tuple(sorted(total(m,z) for z in response_code(c.stages[i])))
    return tuple(dict.fromkeys([*(full(m,k) for k in KINDS),response]))


def thin(m,code,rng):
    """Delete literals as long as every pair stays incompatible."""
    active=list(code)
    order=[(i,j) for i,(z,o) in enumerate(code) for j in range(m) if (z|o)>>j&1]
    rng.shuffle(order)
    for i,j in order:
        a,b=active[i]
        x,y=a&~(1<<j),b&~(1<<j)
        if x*y==0:continue
        if not remaining(m,[*active[:i],norm(x,y),*active[i+1:]]):active[i]=norm(x,y)
    return tuple(sorted(set(active)))


def library(c,i,cap,rng,free=True):
    m=c.sizes[i]
    if m==1:return ((),)
    options=dict.fromkeys(standard(c,i))
    for block in dict.fromkeys(split(c,i)):
        for v in derivations(block):
            options.setdefault(v if free else completed(m,v),None)
    candidates=list(options)
    for v in candidates:
        options.setdefault(completed(m,v),None)
        options.setdefault(completed(m,v,-1),None)
    for sample_bits in sample(m,rng,max(cap,8)):
        if len(options)>=cap:break
        label=tuple(sorted(total(m,z) for z in sample_bits))
        if free:options.setdefault(thin(m,label,rng),None)
        options.setdefault(label,None)
    options=tuple(options)[:cap]
    require(all(legal(m,v) for v in options),'code overlap')
    return options


def prices(c,menus,effort):
    return [matrix(t,menus[i],menus[i+1],effort) for i,t in enumerate(c.stages)]


def teacher(c,menus,effort=1):
    matrices=prices(c,menus,effort)
    path,best,rg=optimum(c,menus,matrices=matrices)
    chosen=[a.index(w) for a,w in zip(menus,path,strict=True)]
    immediate=[np.zeros(1)]
    prefix=[np.zeros(1)]
    paid=0
    where=forced=growth=0
    for j,(cost,depth) in enumerate(matrices):
        row=cost[where]
        where=int(row.argmin())
        immediate.append(row-row.min())
        paid+=int(row.min())
        low=(cost+prefix[-1][:,None]).min(0)
        prefix.append(low-low.min())
        values=cost[chosen[j]]
        if values[chosen[j+1]]>values.min():
            growth+=1
            forced+=int(rg[j+1][values==values.min()].min()>0)
    g,r=construct(c,path,effort)
    require(r['units']==best<=paid,'different cost after extraction')
    fixed={}
    for kind in KINDS:
        plan=[v.index(full(m,kind)) for m,v in zip(c.sizes,menus,strict=True)]
        fixed[kind]=sum(int(x[0][plan[i],plan[i+1]]) for i,x in enumerate(matrices))
    require(best<=min(fixed.values()),'missed fixed code')
    def listing(x):return [v.astype(int).tolist() for v in x]
    return dict(menus=menus,chosen=chosen,best=int(best),greedy=paid,grows=growth,forced=forced,
                fixed=fixed,future=listing(rg),now=listing(immediate),prefix=listing(prefix),result=r,
                local=listing([a for a,b in matrices]))


def collect(c,seed,limit,effort=1,free=True):
    rng=random.Random(seed)
    menus=[library(c,i,limit,rng,free) for i in range(len(c.sizes))]
    return teacher(c,menus,effort)


def config(book,a):
    return dict(manifest=sha(raw(book)),version=code(),cap=a.cap,effort=a.effort,seed=a.seed,
                free=not a.total)


def open_db(path,cfg=None):
    if cfg is None:return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    d=sqlite3.connect(path,timeout=120)
    d.executescript('''pragma journal_mode=wal;
        create table if not exists info (idx integer primary key, data blob);
        create table if not exists cases (part text,idx integer,key text unique,data blob,
             cpu real,wall real,primary key(part,idx));''')
    with d:d.execute('insert or ignore into info values(0,?)',(raw(cfg),))
    require(header(d)==cfg,'wrong settings')
    return d


def header(d):return json.loads(d.execute('select data from info where idx=0').fetchone()[0])


def run(a):
    data=load(a.book)
    db=open_db(a.out,config(data,a))
    for part in a.part:
        total=Counter()
        for i,row in enumerate(data['parts'][part][:a.limit]):
            if i%a.lanes!=a.lane:continue
            key=(part,i,row['digest'])
            record=db.execute('select data,cpu,wall from cases where part=? and idx=? and key=?',key).fetchone()
            if record:
                buf,cpu,wall=record
                item=json.loads(zlib.decompress(buf))
            else:
                tic=time.process_time()
                start=time.monotonic()
                c=reconstruct(row)
                item=collect(c,a.seed+int(row['digest'][:14],16),a.cap,a.effort,not a.total)
                buf=zlib.compress(raw(item),3)
                cpu=time.process_time()-tic
                wall=time.monotonic()-start
                with db:db.execute('insert into cases values(?,?,?,?,?,?)',(*key,buf,cpu,wall))
            total.update(n=1,best=item['best'],greedy=item['greedy'],fixed=min(item['fixed'].values()),
                         free=item['result']['free'],partial=item['result']['free']>0,forced=item['forced'],
                         growth=item['grows'],bytes=len(buf),cpu=cpu,wall=wall)
            if total['n'] in (1,10,25) or total['n']%100==0:print(part,i,dict(total),flush=True)
        print(part,dict(total),'peak_kib',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--total',action='store_true')
    p.add_argument('--part',choices=['train','selection'],nargs='+',default=['selection','train'])
    for k,v in dict(limit=10000,seed=615,effort=1,cap=36,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(8<=a.cap<=128 and 0<=a.lane<a.lanes and 0<=a.effort<=8,'settings')
    run(a)
