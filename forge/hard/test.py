"""Policy transfer to sampled cuts of two excluded synthetic generator families.

This diagnostic scores coverage over every task. Area and slack comparisons
are separately restricted to tasks both methods solve. The mapper labels
isolated programs, so these results never count as whole-circuit gains.
"""
from mine import *
from build import decode
import math
from statistics import mean

def select(args):
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as db:
        if db.execute('select max(seed) from tasks').fetchone()[0]<args.stop:raise ValueError('unfinished source')
        rows=db.execute('select id,kind,problem,guarded,seed from tasks where seed>=? and seed<? and split=? order by id limit ?',
                        (args.start,args.stop,args.split,args.count)).fetchall()
    for tag,kind,raw,guarded,seed in rows:
        if identify(decode_task(raw))!=tag:raise ArithmeticError('split integrity')
        if args.split=='mixed' and kind not in ('blend','mix'):raise ArithmeticError('family overlap')
    if len(rows)!=args.count:raise ValueError('insufficient population')
    return rows

def evaluate(args):
    begin=cpu();wall=time.monotonic()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    rows=select(args)
    tasks=[decode_task(s) for _,_,s,_,_ in rows]
    summary=dict(n=len(tasks),split=args.split,start=args.start,stop=args.stop,
                 data=sha(''.join(x[0] for x in rows).encode()),
                 kinds=dict(Counter(x[1] for x in rows)),guarded=sum(x[3] for x in rows),policies={})
    price=sqlite3.connect(args.prices,timeout=60)
    price.executescript("""
    CREATE TABLE IF NOT EXISTS config(stamp text);
    CREATE TABLE IF NOT EXISTS measured(id text primary key,program text,area real,slack real,batch text);
    CREATE TABLE IF NOT EXISTS groups(id text primary key,n int,cpu real,wall real);
    """)
    code=sha(LIB_HASH.encode()+(ROOT/'pairs/localcost.py').read_bytes())
    if not price.execute('select count(*) from config').fetchone()[0]:
        price.execute('insert into config values(?)',(code,))
        price.commit()
    if price.execute('select stamp from config').fetchone()!=(code,):raise ValueError('prices')
    seen={k:(a,s) for k,a,s in price.execute('select id,area,slack from measured')}
    tables={}
    def checkpoint():
        dest=args.out/'report.json'
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        tmp.replace(dest)
    for label,path,width in args.arm:
        beam=int(width)
        if label in tables or not label.replace('-','').isalnum():raise ValueError('policy')
        t=cpu();w=time.monotonic()
        net=load_model(path)
        raw=sha(Path(path).read_bytes()) if Path(path).is_file() else path
        records=[]
        states=0
        pending={}
        for i in range(0,len(tasks),96):
            solved,n=decode(tasks[i:i+96],net,beam)
            states+=n
            for pos,sol in enumerate(solved,i):
                if sol is None:
                    records.append(None)
                    continue
                problem=tasks[pos]
                if not verify(problem,sol):raise ArithmeticError('failed verification')
                norm=normalized(sol,len(problem.leaves))
                token=identity(norm)
                if token not in seen:pending[token]=norm
                records.append(token)
        run=dict(policy=raw,beam=beam,expanded=states,cpu=round(cpu()-t,4),wall=round(time.monotonic()-w,4),
                 solved=sum(x is not None for x in records),new_maps=len(pending))
        pair=list(pending.items())
        for i in range(0,len(pair),128):
            part=pair[i:i+128]
            c=cpu();a=time.monotonic()
            cost,batch=measure([z for k,z in part],12)
            with price:
                price.execute('insert into groups values(?,?,?,?)',(batch,len(part),cpu()-c,time.monotonic()-a))
                for (k,program),(area,s,_) in zip(part,cost):
                    price.execute('insert into measured values(?,?,?,?,?)',(k,json.dumps(program),area,s,batch))
                    seen[k]=area,s
        actual=[seen[k] if k is not None else None for k in records]
        run['timed']=sum(x is not None and x[1]>=0 for x in actual)
        run['guarded_solved']=sum(r[3] for r,x in zip(rows,actual) if x)
        run['failed_nonpositive']=sum(x is not None and x[0]<=0 for x in actual)
        table={r[0]:[k,v] for r,k,v in zip(rows,records,actual)}
        (args.out/(label+'.json')).write_text(json.dumps(table,separators=(',',':'))+'\n')
        tables[label]=actual
        summary['policies'][label]=run
        print(label,run,flush=True)
        checkpoint()
    summary['paired']={}
    for ref in args.reference:
        old=tables[ref]
        for label,out in tables.items():
            diff=[(a[0],b[0],a[1],b[1]) for a,b in zip(old,out) if a and b and a[1]>=0 and b[1]>=0]
            if not diff:continue
            vals=[1-b/a for a,b,_,_ in diff]
            summary['paired'][label+' vs '+ref]=dict(common=len(vals),mean_fraction=mean(vals),
                         wins=sum(v>0 for v in vals),ties=sum(v==0 for v in vals),losses=sum(v<0 for v in vals),
                         slack_delta=mean(y-x for a,b,x,y in diff),
                         gained=sum(a is None and b is not None for a,b in zip(old,out)),
                         lost=sum(a is not None and b is None for a,b in zip(old,out)))
    summary.update(cpu=round(cpu()-begin,3),wall=round(time.monotonic()-wall,3),
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('complete',summary['data'],summary['cpu'],summary['wall'],flush=True)
    checkpoint()
    price.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','prices','out'):p.add_argument(name,type=Path)
    p.add_argument('--arm',nargs=3,required=True,action='append')
    p.add_argument('--reference',nargs='+',default=[])
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=80)
    p.add_argument('--split',choices=['dev','mixed'],default='mixed')
    p.add_argument('--count',type=int,default=500)
    evaluate(p.parse_args())
