"""Re-label the teacher's feasible frontier by exact suffix minimization.

Only use optimization targets within the stated horizon. A failed search
at horizon three supplies no negative labels for longer programs.
"""
from completions import optimal,np,address
from switch_data import digest,batches
from bank import labels,stamp,fold_batch,compress
from corpus import read,identity
from operand import Empty
from pathlib import Path
from collections import Counter,defaultdict
import argparse,sqlite3,torch,sys,time,json,resource,shutil

def version():
    f=Path(__file__)
    return digest(f.read_bytes()+stamp().encode()+f.with_name('suffix.cpp').read_bytes()+
                  f.with_name('completions.py').read_bytes())

def run(args):
    torch.set_num_threads(1)
    if not args.out.is_file() and shutil.disk_usage(args.out.parent).free<1<<30:raise OSError('space')
    db=sqlite3.connect(args.out,timeout=120)
    db.executescript('''
    create table if not exists settings(code text,config text);
    create table if not exists parts(fold text,i int,sha text,stats text,cpu real,wall real,primary key(fold,i));
    create table if not exists groups(fold text,i int,n int,key text,data blob,primary key(fold,i,n));
    create table if not exists splits(fold text primary key,source text,tasks int);
    ''')
    setup=json.dumps({k:v for k,v in vars(args).items() if k not in ('source','out','until')},sort_keys=True)
    cfg=version(),setup
    if db.execute('select count(*) from settings').fetchone()[0]==0:
        with db:db.execute('insert into settings values(?,?)',cfg)
    if db.execute('select * from settings').fetchall()!=[cfg]:raise ValueError('training recipe')
    counter=0;seen=set();parents={}
    for fold in ('dev','fit','mixed'):
        total=Counter()
        source=list(batches(args.source,args.stop,fold,getattr(args,fold)))
        if not source:raise ValueError('fold')
        manifest=[]
        for lo in range(0,len(source),args.batch):
            items=source[lo:lo+args.batch]
            for k,seed,kind,text in items:
                if k in seen or parents.setdefault(seed,fold)!=fold or ((kind in ('mix','blend'))!=(fold=='mixed')):
                    raise ValueError('data overlap')
                seen.add(k)
            check=digest(repr(items).encode());manifest.append(check)
            old=db.execute('select sha,stats,cpu,wall from parts where fold=? and i=?',(fold,lo)).fetchone()
            if old:
                if old[0]!=check:raise ValueError('data changed')
                total.update(json.loads(old[1]));total.update(cpu=old[2],wall=old[3])
                continue
            t=time.process_time();w=time.monotonic()
            cases=defaultdict(list);stat=Counter(tasks=len(items))
            for key,seed,kind,body in items:
                p,answer=read(body)
                if identity(p)!=key:raise ValueError('task identity')
                for live,target,y in labels(p,answer,key):
                    n=len(live)
                    if n>10:stat['over_limit']+=1;continue
                    cases[n].append((live,target,y))
            with db:
                for n,group in sorted(cases.items()):
                    depth=3 if n<=args.max_three else 2
                    length,values=optimal([(x,p) for x,p,_ in group],depth)
                    stat.update(states=len(length),terminal=int((length<=1).sum()-(length<0).sum()),
                                two=int((length==2).sum()),three=int((length==3).sum()))
                    stat['unknown_'+str(depth)]+=int((length<0).sum())
                    ix=np.flatnonzero(length>=2)
                    if not len(ix):continue
                    x,y=fold_batch([group[i] for i in ix],Empty())
                    greedy=values[ix]
                    correct=greedy==greedy.min(1,keepdims=True)
                    shortest=greedy<255
                    stat.update(solved=len(ix),tokens=2*n*len(ix),actions=y.size,
                          teacher_miss=int((~(shortest&y.astype(bool)).any(1)).sum()),
                          teacher_extra=int((~correct&y.astype(bool)).any(1).sum()),
                          disjoint=int((~(correct&y.astype(bool)).any(1)).sum()),
                          more=int((correct&~y.astype(bool)).any(1).sum()),
                          multiple=int((correct.sum(1)>1).sum()))
                    masks=y+correct.astype(np.uint8)*2+shortest.astype(np.uint8)*4
                    buf=compress(x.reshape(-1,53),masks.ravel())
                    db.execute('insert into groups values(?,?,?,?,?)',(fold,lo,n,digest(buf),buf))
                sec=time.process_time()-t;elapsed=time.monotonic()-w
                db.execute('insert into parts values(?,?,?,?,?,?)',
                        (fold,lo,check,json.dumps(stat,sort_keys=True),sec,elapsed))
                total.update(stat);total.update(cpu=sec,wall=elapsed)
            if lo%(16*args.batch)==0:
                print(fold,lo,total['two'],total['three'],total['disjoint'],round(total['cpu'],2),
                      round(total['wall'],2),flush=True)
            counter+=1
            if args.until and counter>=args.until:return
        split=fold,digest(''.join(manifest).encode()),len(source)
        old=db.execute('select * from splits where fold=?',(fold,)).fetchone()
        if old:
            if old!=split:raise ValueError('different corpus')
        else:
            with db:db.execute('insert into splits values(?,?,?)',split)
        print(fold,split[1],dict(total),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','out'):p.add_argument(key,type=Path)
    for k,v in dict(batch=256,stop=1190,max_three=6,fit=24576,dev=1536,mixed=3072,until=0).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    run(p.parse_args())
