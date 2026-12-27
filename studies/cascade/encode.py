"""Encode production alternatives and their shared dependencies without names."""
from recourse import code as core,arrangement,Flow,np,ints,Counter,raw,pack,inflate,unpack,sha,Path,require
from fabric import config,load
import argparse,sqlite3,time,json,resource,math
from math import log1p,log2


def code():return sha(Path(__file__).read_bytes()+core().encode())


KINDS=('row','column','span','maximal','recode')
WIDTH=45


def pack_chart(c):
    f=arrangement(c)
    dp=ints(c.baseline())+f.cols[:-1]
    shortest=ints(c.baseline('depth'))+f.cols[:-1]
    discounted=ints(c.baseline(prior=f.plan(dp)))+f.cols[:-1]
    # Features describing a legal request and its subtree under a
    # simple additive dynamic program. Inputs are anonymous.
    cost={x:0 for x in c.pin}
    delay={x:0 for x in c.pin}
    leaves={x:1 for x in c.pin}
    roots=set(c.roots)
    a_features=[]
    parallel=[]
    for x in c.order:
        t=c.u.dep[x>>1]
        width=t.bit_count()
        arms=[]
        for a in c.candidates[x]:
            phase,kind,pairs=a.tag
            at=a.local+sum(cost[y] for y in a.inputs)
            dt=a.delay+max(delay[y] for y in a.inputs)
            pins=[v for y in pairs for v in y if v>1]
            n,m=a.shape
            k=len(a.inputs)
            group=[]
            for s in (True,False):
                v=[y for y in a.inputs if (c.u.dep[y>>1]>>a.pivot==0)==s]
                scale=sum(leaves[y] for y in v)
                group.extend((len(v)/4.,log2(scale+1.)/5.,sum(y in c.pin for y in v)/4.,
                              log2(1.+sum(cost[y] for y in v))/8.,max([delay[y] for y in v] or [0])/12.))
            fraction=(t&((1<<a.pivot)-1)).bit_count()/width
            local=[phase,kind=='xor',len(pairs)/4.,a.local/10.,a.delay/3.,a.count/(n*m),
                   a.overlap/(n*m),a.overlap>0,k/4.,len(pins)/8.,sum(v&1 for v in pins)/6.,
                   fraction,abs(fraction-.5),min(fraction,1.-fraction)*width<1.1,
                   log2(width)/6,n/4.,m/4.,sum(y in roots for y in a.inputs)/2.,
                   x in roots,math.log1p(len(c.candidates[x]))/5.,log2(1.+at)/9.,dt/16.,
                   max(delay[y] for y in a.inputs)/16.,max(cost[y] for y in a.inputs)/max(1.,at),
                   *group,*(a.kind==name for name in KINDS)]
            arms.append((at,dt,local))
        best,depth,_=min(arms,key=lambda q:q[:2])
        cost[x]=best
        delay[x]=depth
        leaves[x]=width
        low=min(arm[1] for arm in arms)
        for at,dt,local in arms:
            delta=(at-best)/max(best,1)
            penalty=(dt-low)/max(low,1)
            local.extend((at==best,dt==low,min(delta,3.),log1p(at-best)/5.,min(penalty,3.),(dt-low)/8.))
            a_features.append(local)
    features=np.array(a_features,np.float32)
    require(features.shape==(f.m,WIDTH) and np.isfinite(features).all(),'feature array')
    return dict(**vars(f),x=features,dp=dp,shortest=shortest,discounted=discounted)


def examples(c):
    t=pack_chart(c)
    f=inflate(t)
    costs=[]
    desc=[]
    # Interventions start from both area-first and delay-first
    # programs. The program and clock are retained for paired training.
    for j,(key,trade) in enumerate([('dp',0.),('dp',2.),('shortest',1.)]):
        info,actions,options=f.explore(t[key],steps=12,price=trade,limit=24000)
        t['last'+str(j)]=actions[-1]
        t['live'+str(j)]=(options[-1,actions[-1],0]>=0).astype(np.uint8)
        t['first_prices'+str(j)]=options[0]
        costs.append(info[0,:2].tolist()+info[-1,:3].tolist())
        desc.append(len(info))
    return t,dict(chart=c.signature(),stats=c.stats,prices=costs,steps=desc)


def connect(path,cfg=None):
    if cfg is None:
        return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    db=sqlite3.connect(path,timeout=120)
    db.executescript('''
        pragma journal_mode=wal;
        create table if not exists header (id int primary key,content blob not null);
        create table if not exists sample (fold text, idx int, parent text, cpu real, wall real, report blob, arrays blob,
                          primary key (fold,idx),unique(parent));
    ''')
    with db:db.execute("insert or ignore into header values(0,?)",(raw(cfg),))
    verify(db,cfg)
    return db


def verify(db,cfg):
    require(db.execute("select content from header where id=0").fetchone()[0]==raw(cfg),'database fingerprint')


def spec(book):return dict(protocol=code(),roster=sha(raw(book)))


def generate(a):
    book=load(a.book)
    db=connect(a.out,spec(book))
    counts=Counter()
    for part in a.parts:
        for i,row in enumerate(book['parts'][part][:a.limit]):
            if i%a.lanes!=a.lane:continue
            old=db.execute('select parent,cpu,wall,report from sample where fold=? and idx=?',(part,i)).fetchone()
            if old:
                parent,cpu,wall,report=old
                require(row['digest']==parent,'parent mismatch')
                record=json.loads(report)
            else:
                tick=time.process_time()
                epoch=time.monotonic()
                try:
                    c=config(row)
                    data,record=examples(c)
                    payload=pack(data)
                except ValueError as e:
                    if str(e) not in ('production cap','predicate cap','decision node cap','no partition','operation cap'):
                        raise
                    record=dict(reason=str(e))
                    payload=None
                cpu=time.process_time()-tick
                wall=time.monotonic()-epoch
                with db:db.execute('insert into sample values(?,?,?,?,?,?,?)',
                                  (part,i,row['digest'],cpu,wall,raw(record),payload))
            counts.update(n=1,cpu=cpu,wall=wall)
            if 'reason' in record:
                counts[record['reason']]+=1
            else:
                counts.update(**record['stats'])
                first=record['prices'][0]
                counts.update(base=first[0],final=first[2],changed=first[2]<first[0])
            if counts['n'] in (1,10) or counts['n']%50==0:
                print(part,i,dict(counts),flush=True)
    print('done',dict(counts),'peak',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--parts',nargs='+',choices=['train','selection'],default=['train','selection'])
    for k,v in dict(limit=2000,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.lane<a.lanes and a.limit>0,'bounds')
    generate(a)

