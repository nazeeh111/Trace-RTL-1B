"""Prepare unseen-family choices once, before using a learned area model.

Every method sees the same verified solutions behind the original output
cone. The incumbent is present, including when the generator did not solve
the problem. Save tool results in a separate record from the model inputs.
"""
from measured import recover,extract,measure,cpu,LIB_HASH,FLOW,STA,sha,version
from rollout import digest,write
from operand import Policy,fingerprint
from trial import select
from specification import Solution
from search import solve,torch
from pathlib import Path
from collections import Counter
import json,time,resource,sqlite3,argparse,zlib

def propose(args,data,model,header):
    choices={}
    stats=Counter()
    for i in range(0,len(data),args.group):
        rows=data[i:i+args.group]
        path=args.out/('plans-%06d.json'%i)
        token=digest([header,i,[k for k,*_ in rows]])
        if path.exists():
            part=json.loads(path.read_text())
            if part['token']!=token:raise ValueError('proposal manifest')
        else:
            t=cpu();w=time.monotonic()
            req=[(p,min(args.limit,len(a.gates)+1)) for _,_,_,p,a in rows]
            programs,used=solve(req,('contract',1,model),beam=args.beam,limit=args.limit,extra=1)
            entries={}
            for (k,_,_,p,src),options in zip(rows,programs,strict=True):
                entries[k]=[[r.gates,r.roots] for r in options if r!=src]
            part=dict(token=token,choices=entries,expanded=sum(used),
                      cpu=round(cpu()-t,5),wall=round(time.monotonic()-w,5))
            write(path,part)
        choices.update(part['choices'])
        stats.update(expanded=part['expanded'],cpu=part['cpu'],wall=part['wall'])
        print('proposed',len(choices),round(stats['cpu'],2),flush=True)
    return choices,stats

def build(args,choices,header,parents,seen):
    t0=cpu();start=time.monotonic()
    db=sqlite3.connect(args.out/'programs.sqlite')
    db.executescript('''
    create table if not exists settings(token text, cpu real, wall real);
    create table if not exists graphs(id text primary key, inputs int, outputs int, body blob);
    create table if not exists choices(id text primary key, seed int, overlap int, options text);
    ''')
    token=digest([header,choices,sorted(seen)])
    old=db.execute('select token from settings').fetchone()
    if old:
        if old!=(token,):raise ValueError('different portfolio')
    else:
        with db:
            def implementation(h):
                if not h.out:return 'free'
                key=sha(h.binary())
                db.execute('insert or ignore into graphs values(?,?,?,?)',
                           (key,h.n,len(h.out),zlib.compress(h.binary(),1)))
                return key
            for key,g,view,q,inc in recover(args.source,args.ledger,choices):
                before,obs=extract(g,view,q)
                items={implementation(before):inc.charge()}
                for gates,roots in choices[key]:
                    plan=Solution(tuple(map(tuple,gates)),tuple(roots)).verify(q.problem)
                    h,out=extract(g,view,q,plan)
                    if out!=obs:raise ArithmeticError('different boundary')
                    items.setdefault(implementation(h),plan.charge())
                overlap=int(any(k in seen for k in items))
                db.execute('insert into choices values(?,?,?,?)',
                           (key,parents[key],overlap,json.dumps(list(items.items()))))
            n=db.execute('select count(*) from choices').fetchone()[0]
            if n!=len(choices):raise ValueError('missing cases')
            db.execute('insert into settings values(?,?,?)',(token,cpu()-t0,time.monotonic()-start))
    return db

def graphs(db):
    from specification import Graph
    for k,n,m,b in db.execute('select * from graphs order by id'):
        raw=zlib.decompress(b)
        if sha(raw)!=k:raise ValueError('damaged graph')
        yield k,Graph.load(raw,n,m)

def implement(args,db,header):
    pool=dict(graphs(db))
    keys=sorted(pool)
    costs={'free':[0.,None]}
    budget=Counter()
    for i in range(0,len(keys),args.batch):
        part=keys[i:i+args.batch]
        token=digest([header,i,part])
        path=args.out/('cost-%06d.json'%i)
        if path.exists():
            row=json.loads(path.read_text())
            if row['token']!=token:raise ValueError('changed mapping')
        else:
            t=cpu();w=time.monotonic()
            pairs,h=measure([pool[k] for k in part])
            row=dict(token=token,net=h,results=pairs,cpu=round(cpu()-t,5),wall=round(time.monotonic()-w,5))
            write(path,row)
        costs.update(zip(part,row['results'],strict=True))
        budget.update(cpu=row['cpu'],wall=row['wall'],batches=1)
        if i%(args.batch*10)==0:print('implemented',min(i+args.batch,len(keys)),len(keys),flush=True)
    return costs,budget

def run(args):
    torch.set_num_threads(1)
    if not (1<=args.beam<=12 and 2<=args.limit<=12 and min(args.batch,args.count,args.group)>0):
        raise ValueError('budget')
    data=select(args.source,args.start,args.stop,'mixed',args.count)
    parents={k:s for k,s,*_ in data}
    with sqlite3.connect(f'file:{args.fit}?mode=ro',uri=True) as ref:
        seen=set(k for k, in ref.execute('select id from graphs'))
        if not seen:raise ValueError('empty fit')
        roots=set(parents.values())
        if any(k in parents or s in roots for k,s in ref.execute('select id,seed from cases')):
            raise ValueError('split overlap')
    args.out.mkdir(exist_ok=True,parents=True)
    settings={k:getattr(args,k) for k in ('start','stop','count','beam','limit','batch','group')}
    header=dict(manifest=digest(list(parents.items())),families=Counter(q[2] for q in data),
                code=sha(Path(__file__).read_bytes()+Path(__file__).with_name('measured.py').read_bytes()),
                policy=sha(args.policy.read_bytes()),features=fingerprint(),library=LIB_HASH,
                mapping=sha((FLOW+STA).encode()),corpus=version(),settings=settings,fit_graphs=digest(sorted(seen)))
    plans,search=propose(args,data,Policy(args.policy),header)
    db=build(args,plans,header,parents,seen)
    record=db.execute('select * from settings').fetchone()
    print('programs',record,flush=True)
    costs,budget=implement(args,db,header)
    write(args.out/'costs.json',costs)
    report=dict(meta=header,search=search,prepare=record,mapping=budget,costs=digest(costs),
              peak_kib=max(resource.getrusage(t).ru_maxrss for t in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]))
    write(args.out/'report.json',report)
    print('done',report,flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','ledger','policy','fit','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=600,stop=1190,count=2048,batch=96,group=128,beam=6,limit=7).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
