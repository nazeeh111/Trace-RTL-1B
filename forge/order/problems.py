"""Original synthetic multi-output problems. Assign whole families first."""
from cofactors import axes,canonical,key,np,records,solve,gather
from pathlib import Path
from collections import Counter
import json,zlib,random,argparse,time,sqlite3,resource,hashlib,shutil

FOLDS={'fit':('cube','routing','parity','overlay','cascade'),
       'dev':('threshold','comparator'),
       'unseen':('address','arbiter','masked','flags')}
def version():return key(Path(__file__))

def identity(n,roots):
    """Reject even spectral collisions. Invariant to pin order and signs.

    The absolute Walsh spectrum grouped by degree is unchanged by input
    negation or permutation. Use the sorted multiset across distinct outputs.
    """
    m=1<<n
    b=b''.join(x.to_bytes(m//8,'little') for x in roots)
    a=np.unpackbits(np.frombuffer(b,np.uint8),bitorder='little').astype(np.int16)
    a=1-2*a
    for i in range(n):
        u=a.reshape(-1,2,1<<i)
        left=u[:,0].copy()
        u[:,0]+=u[:,1]
        u[:,1]=left-u[:,1]
    order=np.fromiter((k.bit_count() for k in range(m)),dtype=np.int32)
    rows=np.sort(np.abs(a.reshape(-1,m))+order*(m+1),axis=1).astype('<i4')
    return hashlib.sha256(bytes([n])+b''.join(sorted(x.tobytes() for x in rows))).hexdigest()

def draw(k,seed):
    folds=[f for f,v in FOLDS.items() if k in v]
    fold,=folds
    r=random.Random('trace-order-v1/'+k+'/'+str(seed))
    n=r.choice({'fit':(5,6,6,7,7),'dev':(6,7,8),'unseen':(8,8,9)}[fold])
    m,inp=axes(n)
    pins=r.sample([i^(m if r.randrange(2) else 0) for i in inp],n)
    w=r.randint(3,10)
    def mux(sel,a,b):return (sel&b)|(~sel&a)
    def gate(xs,all_):
        result=m if all_ else 0
        for u in xs:
            if all_:result&=u
            else:result|=u
        return result
    def sample(xs,lo=2,hi=4):
        return r.sample(xs,r.randint(lo,min(hi,len(xs))))
    def cube():return gate([x^(r.randrange(2)*m) for x in sample(pins,2,n-1)],True)
    if k=='cube':
        xs=[cube() for _ in range(w+4)]
        outputs=[gate(sample(xs,2,6),False) for _ in range(w)]
    if k=='routing':
        xs=pins.copy()
        for _ in range(3*w):xs.append(mux(r.choice(pins),*r.sample(xs,2)))
        outputs=xs[-w:]
    if k=='parity':
        xs=pins.copy()
        for _ in range(3*w):
            a,b=r.sample(xs,2)
            xs.append(a^b if r.randrange(2) else a&b)
        outputs=xs[-w:]
    if k=='overlay':
        banks=[gate(sample(pins),r.randrange(2)) for _ in range(4)]
        outputs=[mux(r.choice(banks),x,y) for x,y in (r.sample(pins,2) for _ in range(w))]
    if k=='cascade':
        outputs=[pins[0]]
        for _ in range(w+2):
            a,b=sample(pins,2,2)
            outputs.append(mux(outputs[-1],a,b^outputs[r.randrange(len(outputs))]))
    if k=='threshold':
        c=[r.randint(1,24) for x in pins]
        totals=[sum(a*((x>>j)&1) for x,a in zip(pins,c)) for j in range(1<<n)]
        outputs=[sum(int(v>=t)<<j for j,v in enumerate(totals)) for t in r.sample(range(1,sum(c)),w)]
    if k=='comparator':
        outputs=[]
        for _ in range(w):
            q=r.randrange(2)*m
            for a,b in zip(sample(pins,2,n//2),sample(pins,2,n//2)):
                q=mux(a^b,q,b)
            outputs.append(q)
    if k=='address':
        # Overlapping groups of decoded, partly masked instruction fields.
        words=[r.randrange(1<<n) for _ in range(2*w+6)]
        xs=[gate([v if tag>>i&1 else v^m for i,v in enumerate(pins) if r.random()<.78],True)
            for tag in words]
        outputs=[gate(sample(xs,2,8),False) for _ in range(w)]
    if k=='arbiter':
        enable=m
        order=[]
        for i,a in enumerate(pins):
            ask=a if i<2 or r.random()<.32 else a^r.choice(pins[:i])
            order.append(enable&ask)
            enable&=~ask
        outputs=[gate(sample(order,2,n-1),False) for _ in range(w)]
    if k=='masked':
        gate1,p0,p1=pins[:3]
        bus=pins[3:]
        s,t=r.sample(range(1,len(bus)),2)
        outputs=[mux(p1,mux(p0,a,bus[(i+s)%len(bus)]),mux(p0,bus[(i+t)%len(bus)],x))&gate1
                 for i,(a,x) in enumerate(zip(bus,r.sample(bus,len(bus))))]
        outputs.extend([mux(r.choice(bus),gate1,p1)&p0,mux(p0,p1,r.choice(bus))^gate1])
    if k=='flags':
        # Prefix carries and flags shared with masked operations.
        carry=pins[-1] if n%2 else 0
        sums=[];outputs=[]
        for a,b in zip(pins[0:-1:2],pins[1::2]):
            sums.append(a^b^carry)
            carry=mux(a^b,a,carry)
            outputs.append(carry^(r.choice(pins) if r.randrange(2) else 0))
        outputs.extend([gate(sums,False),sums[-1],sums[-1]^carry])
        outputs+=[u&r.choice(pins) for u in sums]
    roots=canonical(n,outputs)
    if len(roots)<2:return
    # Reject unused dimensions before taking a trajectory.
    for x in range(n):
        if not any((v^(v>>(1<<x)))&~inp[x]&(m^inp[x]) for v in roots):return
    return n,roots

def generate(family,seed,n,roots):
    table=records(n,roots,True)
    value,actions=solve(table)
    if not 0<value[0]<65535:raise ArithmeticError('objective')
    raw=np.asarray([len(roots),value[0]],'<u2').tobytes()
    raw+=b''.join(x.to_bytes((1<<n)//8,'little') for x in roots)
    trials=[]
    if family in FOLDS['fit'] or family in FOLDS['dev']:
        rng=random.Random(seed+391)
        masks={0}
        for mode in range(2):
            mask=0
            for pos in range(n-3):
                available=[j for j in range(n) if not mask>>j&1]
                i=min(available,key=lambda a:actions[mask,a]) if mode else rng.choice(available)
                mask|=1<<i
                masks.add(mask)
        for mask in sorted(masks):
            row=actions[mask]
            q=row[row>=0]
            z=gather(table,mask)
            if q.min()==q.max() or z[0,0,0]==0:continue
            if q.max()>=65536 or z.max()>=65536:raise ArithmeticError('label overflow')
            trials.append((len(q),z.astype('<u2').tobytes()+q.astype('<u2').tobytes()))
    return raw,zlib.compress(b''.join(bytes([k])+x for k,x in trials),1),len(trials),int(value[0])

def cases(db,fold):
    for name,seed,tag,n,raw in db.execute('select family,seed,tag,n,body from items where fold=? order by tag',(fold,)):
        count,best=np.frombuffer(raw[:4],'<u2')
        size=(1<<n)//8
        rows=tuple(int.from_bytes(raw[i:i+size],'little') for i in range(4,len(raw),size))
        if len(rows)!=count or identity(n,rows)!=tag:raise ValueError('specification')
        yield name,seed,tag,n,rows,int(best)

def examples(db,fold):
    for tag,packed in db.execute('select tag,labels from items where fold=? order by tag',(fold,)):
        raw=zlib.decompress(packed)
        i=0
        while i<len(raw):
            n=raw[i];i+=1
            size=n*(n+1)*16
            data=np.frombuffer(raw,'<u2',size+n,i)
            yield tag,data[:size].reshape(n+1,n,16),data[size:]
            i+=2*(size+n)
        if i!=len(raw):raise ArithmeticError('sample length')

def start(path):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    if db.execute('select code from setup').fetchall()!=[(version(),)]:raise ValueError('data revision')
    return db

def run(args):
    if not args.path.exists() and shutil.disk_usage(args.path.parent).free<2<<30:raise OSError('space')
    cfg=json.dumps([args.fit,args.dev,args.unseen,FOLDS],sort_keys=True)
    db=sqlite3.connect(args.path)
    db.executescript('''create table if not exists setup(code text,config text);
    create table if not exists items(fold text,family text,seed int,tag text primary key,n int,body blob,labels blob);
    create table if not exists completed(family text,i int,stats text,cpu real,wall real,primary key (family,i));''')
    if not db.execute('select * from setup').fetchall():
        with db:db.execute('insert into setup values(?,?)',(version(),cfg))
    if db.execute('select * from setup').fetchall()!=[(version(),cfg)]:raise ValueError('setup')
    for fold,groups in FOLDS.items():
        for name in groups:
            total=Counter()
            for index in range(0,getattr(args,fold),64):
                prev=db.execute('select stats,cpu,wall from completed where family=? and i=?',(name,index)).fetchone()
                if prev:
                    total.update(json.loads(prev[0]));total.update(cpu=prev[1],wall=prev[2])
                    continue
                t=time.process_time();w=time.monotonic()
                stats=Counter()
                with db:
                    for seed in range(index,min(index+64,getattr(args,fold))):
                        task=draw(name,seed)
                        if not task:stats['degenerate']+=1;continue
                        n,roots=task
                        tag=identity(n,roots)
                        if db.execute('select 1 from items where tag=?',(tag,)).fetchone():stats['duplicate']+=1;continue
                        raw,rows,amount,cost=generate(name,seed,n,roots)
                        db.execute('insert into items values(?,?,?,?,?,?,?)',(fold,name,seed,tag,n,raw,rows))
                        stats.update(cases=1,labels=amount,cost=cost)
                    times=[time.process_time()-t,time.monotonic()-w]
                    db.execute('insert into completed values(?,?,?,?,?)',(name,index,json.dumps(stats),*times))
                total.update(stats);total.update(cpu=times[0],wall=times[1])
                if index%1024==0:print(name,index,total['cases'],total['cpu'],flush=True)
            print(name,dict(total),flush=True)
    print('complete',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--fit',type=int,default=4000)
    p.add_argument('--dev',type=int,default=640)
    p.add_argument('--unseen',type=int,default=560)
    run(p.parse_args())
