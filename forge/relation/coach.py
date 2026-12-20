"""Generate checked, lower-cost alternatives to incumbent programs.

This is offline search. No policy is updated during decoding. Budgets
and fingerprints are part of each persistent teacher database.
"""
from pathlib import Path
import argparse,sqlite3,json,time,resource,hashlib
from collections import Counter
from lesson import snapshot
from corpus import read,identity,version
from search import configure,solve,torch

def code():
    return hashlib.sha256(version().encode()+b''.join(Path(__file__).with_name(f).read_bytes() for f in (
        'search.py','network_joint.py','terminal.cpp','shrink.py','contract.cpp'))).hexdigest()
def suite(args):
    desc=[]
    for path,width in args.arm:
        src=Path(path.split('+',1)[-1].split(':',1)[-1])
        digest=hashlib.sha256(src.read_bytes()).hexdigest() if src.is_file() else path
        desc.append([path.split('+')[0] if '+' in path else None,digest,int(width)])
    return json.dumps(dict(version=code(),arms=desc,limit=args.limit,extra=args.extra,batch=args.batch),sort_keys=True)

def run(args):
    torch.set_num_threads(1)
    db=sqlite3.connect(args.out,timeout=30)
    db.executescript("""
    pragma journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS params(stamp text);
    CREATE TABLE IF NOT EXISTS replay(id text primary key,seed int,answer text,cost int,goal int,mutual int,first int,visits int,plans int);
    CREATE TABLE IF NOT EXISTS teachers(first_id text primary key,count int,cpu real,wall real);
    """)
    old=db.execute('select stamp from params').fetchone()
    key=suite(args)
    if old and old!=(key,):raise ValueError('teacher mismatch')
    if not old:
        with db:db.execute('insert into params values(?)',(key,))
    rows=snapshot(args.source,args.stop)
    seen={k for k, in db.execute('select id from replay')}
    todo=[(k,seed,body) for k,seed,kind,fold,body in rows if k not in seen and fold=='fit']
    arms=[(configure(path),int(width)) for path,width in args.arm]
    stats=Counter()
    print('inputs',len(todo),'resume',len(seen),key,flush=True)
    first=time.process_time();begin=time.monotonic()
    for offset in range(0,len(todo),args.batch):
        t=time.process_time();w=time.monotonic()
        part=todo[offset:offset+args.batch]
        tasks=[read(row) for tag,seed,row in part]
        req=[(p,min(len(a.gates),args.limit)) for p,a in tasks]
        possible=[{} for _ in req];visits=Counter()
        for arm,(net,width) in enumerate(arms):
            out,spent=solve(req,net,beam=width,limit=args.limit,extra=args.extra)
            for i,(programs,n) in enumerate(zip(out,spent)):
                visits[i]+=n
                for plan in programs:possible[i].setdefault(plan,arm)
        with db:
            for i,((tag,seed,_),(p,a)) in enumerate(zip(part,tasks)):
                if identity(p)!=tag:raise ArithmeticError('problem')
                opts=possible[i]
                stats['tasks']+=1;stats['plans']+=len(opts)
                body=None;cost=a.charge();arm=-1;synergy=0
                if opts:
                    stats['found']+=1
                    best=min(opts,key=lambda x:(x.charge(),x.gates,x.roots))
                    if best.charge()<cost:
                        x,y=best.verify(p).run(p)
                        u,v=a.run(p)
                        synergy=int(not p.valid(x,v) or not p.valid(u,y))
                        arm=opts[best];cost=best.charge()
                        stats['gain']+=a.charge()-cost
                        stats['improved']+=1
                        stats['mutual']+=synergy
                        body=json.dumps([best.gates,best.roots],separators=(',',':'))
                db.execute('insert into replay values(?,?,?,?,?,?,?,?,?)',(tag,seed,body,a.charge(),cost,synergy,arm,visits[i],len(opts)))
            db.execute('insert into teachers values(?,?,?,?)',(part[0][0],len(part),time.process_time()-t,time.monotonic()-w))
        if offset%(5*args.batch)==0 or offset+args.batch>=len(todo):
            print(part[-1][1],dict(stats),round(time.process_time()-first,3),round(time.monotonic()-begin,3),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--arm',action='append',nargs=2,required=True)
    for k,v in dict(stop=100,limit=7,extra=0,batch=96).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
