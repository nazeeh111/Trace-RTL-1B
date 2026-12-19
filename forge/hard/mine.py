"""Recover multiple exact implementations per bounded partial function.

Supervision is generated from locally measured Liberty implementations, never
from the test processors. A cut can have no completion at all. Preserve misses,
the first hit, and all distinct beam completions for controlled comparisons.
"""
from cuts import *
import numpy as np
from build import scores,simulate,load_model
from localcost import canonical,identity,measure,cpu,LIB_HASH

def active(sol,n):
    """Drop dead steps, retaining signal indices and topological order."""
    steps,root,neg=sol
    needed={root}
    for k in range(len(steps)-1,-1,-1):
        if n+k in needed:needed.update(steps[k][:2])
    indices={i:i for i in range(n)}
    program=[]
    for j,(a,b,k) in enumerate(steps,n):
        if j not in needed:continue
        indices[j]=n+len(program)
        program.append((indices[a],indices[b],k))
    return tuple(program),indices[root],neg

def normalized(sol,n):
    if n>12:raise ValueError('extra leaves')
    def f(i):return i if i<n else i-n+12
    return canonical(([(f(i),f(j),k) for i,j,k in sol[0]],f(sol[1]),sol[2]),12)

def collect(tasks,net,beam,cap):
    rng=np.random.default_rng(19)
    states=[State(i,tuple(a&t.care for a in t.leaves),(),0.) for i,t in enumerate(tasks)]
    solutions=[{} for _ in tasks]
    first_depth={}
    visits=Counter()
    while states:
        groups=defaultdict(list)
        for s in states:
            t=tasks[s.task]
            found=solutions[s.task]
            ans=complete(s,t)
            if ans is not None:
                clean=active(ans,len(t.leaves))
                if not verify(t,clean):raise ArithmeticError('incorrect completion')
                first_depth.setdefault(s.task,len(s.program))
                if len(found)<cap:found.setdefault(clean,s.logp)
            elif len(s.program)+1<t.budget:
                groups[len(s.signals)].append(s)
        states=[]
        for n,group in groups.items():
            # Search at most one level past the shortest solution.
            pool=[s for s in group if len(solutions[s.task])<cap and
                  len(s.program)<=first_depth.get(s.task,99)]
            if not pool:continue
            dist=scores(pool,tasks,net,rng)
            buckets=defaultdict(dict)
            for s,logps in zip(pool,dist):
                visits[s.task]+=1
                t=tasks[s.task]
                x=s.signals
                used={0,*(key(v,t.care) for v in x)}
                bucket=buckets[s.task]
                count=0
                for z in np.argsort(-logps,kind='stable'):
                    if logps[z]<=-1000:break
                    ij,k=divmod(int(z),5)
                    i,j=divmod(ij,n)
                    v=simulate(k,x[i],x[j],t.care)
                    token=key(v,t.care)
                    if token in used:continue
                    ident=frozenset(used|{token})
                    p=s.logp+float(logps[z])
                    if ident not in bucket or bucket[ident].logp<p:
                        bucket[ident]=State(s.task,x+(v,),s.program+((i,j,k),),p)
                    count+=1
                    if count>=beam+2:break
            for bucket in buckets.values():
                states.extend(sorted(bucket.values(),key=lambda s:-s.logp)[:beam])
    return solutions,visits

def search(args):
    start=time.monotonic();t0=cpu()
    torch.set_num_threads(1)
    nets=[load_model(args.net),'fold']
    d=sqlite3.connect(args.dest,timeout=30)
    d.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS config(code text);
    CREATE TABLE IF NOT EXISTS attempts(id text primary key,seed int,fold text,programs text,visits int);
    CREATE TABLE IF NOT EXISTS prices(id text primary key,program text,area real,slack real,counts text,batch text);
    CREATE TABLE IF NOT EXISTS batches(id text primary key,n int,cpu real,wall real);
    CREATE TABLE IF NOT EXISTS progress(n int,hits int,paths int,expansions int,cpu real,wall real);
    """)
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as src:
        stamp=src.execute('select code from version').fetchone()[0]
        rows=src.execute('select id,seed,split,problem from tasks where seed<? order by seed,id',(args.stop,)).fetchall()
    sig=sha((stamp+repr([args.beam,args.cap,LIB_HASH])).encode()+args.net.read_bytes()+Path(__file__).read_bytes()+
            (ROOT/'pairs/localcost.py').read_bytes())
    old=d.execute('select code from config').fetchone()
    if old and old!=(sig,):raise ValueError('incompatible checkpoint')
    if not old:d.execute('insert into config values(?)',(sig,))
    d.commit()
    done={k for k, in d.execute('select id from attempts')}
    seen={k for k, in d.execute('select id from prices')}
    jobs=[r for r in rows if r[0] not in done]
    print('available',len(rows),'remaining',len(jobs),'cached',len(seen))
    if args.count:jobs=jobs[:args.count]
    hits=paths=expansions=0
    for base in range(0,len(jobs),128):
        t=cpu();w=time.monotonic()
        part=jobs[base:base+128]
        tasks=[decode_task(s) for _,_,_,s in part]
        answers=[collect(tasks,net,args.beam,args.cap) for net in nets]
        pending={}
        records=[]
        for j,(k,seed,split,_) in enumerate(part):
            alternatives={};visits=0
            for origin,(results,num) in enumerate(answers):
                visits+=num[j]
                for rank,(sol,logp) in enumerate(results[j].items()):
                    norm=normalized(sol,len(tasks[j].leaves))
                    token=identity(norm)
                    if token not in seen:pending[token]=norm
                    entry=alternatives.setdefault(sol,[sol,token,[]])
                    entry[-1].append([origin,rank,round(logp,6)])
            records.append((k,seed,split,json.dumps(list(alternatives.values()),separators=(',',':')),visits))
        with d:
            pairs=list(pending.items())
            for i in range(0,len(pairs),128):
                tc=cpu();wc=time.monotonic()
                unit=pairs[i:i+128]
                labels,digest=measure([x for _,x in unit],12)
                if len(labels)!=len(unit):raise ArithmeticError('incomplete measurements')
                d.execute('insert into batches values(?,?,?,?)',(digest,len(unit),cpu()-tc,time.monotonic()-wc))
                d.executemany('insert into prices values(?,?,?,?,?,?)',
                   [(k,json.dumps(v),a,s,json.dumps(cnt),digest) for (k,v),(a,s,cnt) in zip(unit,labels)])
            d.executemany('insert into attempts values(?,?,?,?,?)',records)
            h=sum(x[3]!='[]' for x in records)
            p=sum(len(json.loads(x[3])) for x in records)
            e=sum(x[-1] for x in records)
            d.execute('insert into progress values(?,?,?,?,?,?)',(len(records),h,p,e,cpu()-t,time.monotonic()-w))
        seen.update(pending)
        hits+=h;paths+=p;expansions+=e
        if base%1024==0 or base+128>=len(jobs):
            print('done',base+len(part),'found',hits,'paths',paths,'states',expansions,'maps',len(seen),
                  'cpu',round(cpu()-t0,2),'wall',round(time.monotonic()-start,2),
                  'rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    d.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','dest','net'):p.add_argument(k,type=Path)
    p.add_argument('--stop',type=int,default=600)
    p.add_argument('--beam',type=int,default=8)
    p.add_argument('--cap',type=int,default=10)
    p.add_argument('--count',type=int)
    search(p.parse_args())
