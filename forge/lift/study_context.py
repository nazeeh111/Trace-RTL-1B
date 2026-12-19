"""Unseen-space coverage under paired context interventions."""
import argparse,sqlite3,json,time,resource
from pathlib import Path
import numpy as np
import torch
from contextual import Guide
from semantic import initialize,infer,Backbone,REV
from diagnose import search,bench,verify,source_hash,digest

def build(args,tasks):
    db=sqlite3.connect(args.cache)
    initialize(db)
    rows={k:(np.frombuffer(x,np.float32),z) for k,x,z in db.execute('select signature,x,z from context')}
    more=[t for t in tasks if t[1] not in rows]
    if more:
        t=time.process_time();w=time.monotonic()
        model=Backbone(args.base)
        for i in range(0,len(more),args.batch):
            part=more[i:i+args.batch]
            added=infer(model,[a[-1] for a in part])
            with db:
                db.executemany('insert into context values(?,?,?,?)',[(key,seed,x.tobytes(),z) for (seed,key,_),(x,z) in zip(part,added)])
            rows.update((key,data) for (_,key,_),data in zip(part,added))
            print('precompute',i+len(part),len(more),'cpu',round(time.process_time()-t,3),'wall',round(time.monotonic()-w,3),
                  'rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()
    return rows

def test(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    groups={k:bench(k,args.count,args.start) for k in args.groups}
    inputs=build(args,[t for g in groups.values() for t in g])
    if args.cache_only:return
    for k,items in groups.items():
        tasks=[t[-1] for t in items]
        ctx=[inputs[t[1]] for t in items]
        variants={'lora':('full','off','remove','shuffle','q8'),'local':('full','shuffle'),'fixed':('full',),'static':('full',)}
        for mode in args.modes:
            for variant in variants[mode]:
                if variant not in args.variants:continue
                name=mode+('' if variant=='full' else '-'+variant)
                path=args.models/f'{mode}-{args.seed}/best.safetensors'
                t=time.process_time()
                net=Guide(path,q8=variant=='q8',remove=variant=='remove',off=variant=='off')
                order=np.arange(len(tasks))
                if variant=='shuffle':order=np.roll(order,1)
                scorers=net.batch([tasks[i] for i in order],[ctx[i] for i in order])
                load=time.process_time()-t
                ctl=dict(model=digest(path.read_bytes()),intervention=variant,backbone=REV,
                         corpus=digest(''.join(i[1] for i in items).encode()),group=k,count=args.count,
                         start=args.start,limit=args.limit,ceiling=args.ceiling,weight=args.weight,code=source_hash())
                rows=[]
                dest=args.out/f'{k}-{name}.json'
                if dest.is_file():
                    result=json.loads(dest.read_text())
                    if ctl!=result['control']:raise ValueError('checkpoint settings')
                    rows=result['runs']
                    load=result['load']
                for i in range(len(rows),len(tasks)):
                    seed,key,task=items[i]
                    w=time.monotonic();t=time.process_time()
                    answer=search(task,scorers[i],limit=args.limit,seed=seed,ceiling=args.ceiling,weight=args.weight)
                    if answer['plan'] is not None:verify(task,answer['plan'])
                    rows.append(dict(seed=seed,digest=key,cpu=time.process_time()-t,wall=time.monotonic()-w,**answer))
                    if len(rows)%32==0 or len(rows)==len(tasks):
                        tmp=dest.with_suffix('.part')
                        tmp.write_text(json.dumps(dict(control=ctl,load=load,runs=rows,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
                        tmp.replace(dest)
                solved=[r for r in rows if r['cost'] is not None]
                print(k,name,'solved',len(solved),len(rows),'first/best',
                      *[round(sum(r[j] for r in solved)/max(1,len(solved)),3) for j in ['first','cost']],
                      'cpu',round(sum(r['cpu'] for r in rows),3),'wall',round(sum(r['wall'] for r in rows),3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','cache','models','out'):p.add_argument(k,type=Path)
    p.add_argument('--groups',nargs='+',default=['small','validate'])
    p.add_argument('--modes',nargs='+',default=['lora','static','local','fixed'])
    p.add_argument('--variants',nargs='+',default=['full','off','remove','q8','shuffle'])
    p.add_argument('--cache-only',action='store_true')
    for k,v in [('batch',64),('count',160),('start',3000000),('limit',12),('seed',319),('ceiling',137)]:p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--weight',type=float,default=1.55)
    test(p.parse_args())
