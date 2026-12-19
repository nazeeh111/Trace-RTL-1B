"""Equal expansions, separate first completion and best verified program results."""
from pathlib import Path
import time,json,resource,argparse
from collections import Counter
from decoder import search,verify
from corpus import family,digest,signature,source_hash

def bench(group,count,start):
    seen=set();items=[]
    for seed in range(start,start+count*4):
        task,_=family(seed,group)
        if task is None:continue
        key=signature(task)
        if key in seen:continue
        seen.add(key)
        items.append((seed,key,task))
        if len(items)==count:return items
    raise ValueError('insufficient unique problems')

def test(args):
    import torch
    from learn import Scorer
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    for group in args.groups:
        tasks=bench(group,args.count,args.start)
        summary={}
        for name,path in args.models:
            init=time.process_time()
            quant=path.startswith('q8:')
            if quant:path=path[3:]
            net=None if path=='analytic' else path if path in ('uniform','random') else Scorer(path,quant)
            load=time.process_time()-init
            ctl=dict(model=path if net is None or isinstance(net,str) else digest(Path(path).read_bytes()),
                     int8=quant,corpus=digest(''.join(i[1] for i in tasks).encode()),group=group,count=args.count,
                     start=args.start,limit=args.limit,ceiling=args.ceiling,weight=args.weight,code=source_hash())
            rows=[]
            dest=args.out/f'{group}-{name}.json'
            if dest.is_file():
                result=json.loads(dest.read_text())
                if ctl!=result['control']:raise ValueError('checkpoint settings')
                rows=result['runs']
                load=result['load']
            for seed,key,task in tasks[len(rows):]:
                t=time.monotonic();c=time.process_time()
                sol=search(task,net,limit=args.limit,weight=args.weight,ceiling=args.ceiling,seed=seed)
                if sol['plan'] is not None:verify(task,sol['plan'])
                rows.append(dict(seed=seed,digest=key,cpu=time.process_time()-c,wall=time.monotonic()-t,**sol))
                if len(rows)%32==0 or len(rows)==len(tasks):
                    tmp=dest.with_suffix('.part')
                    tmp.write_text(json.dumps(dict(control=ctl,load=load,runs=rows,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
                    tmp.replace(dest)
            successes=[r for r in rows if r['cost'] is not None]
            summary[name]=rows
            print(group,name,'solved',len(successes),len(rows),'first/best unit cost',
                  *[round(sum(r[k] for r in successes)/max(1,len(successes)),3) for k in ['first','cost']],
                  'cpu',round(sum(r['cpu'] for r in rows),3),'wall',round(sum(r['wall'] for r in rows),3),flush=True)
            base=next(iter(summary.values()))
            if base is rows:continue
            cnt=Counter()
            for a,b in zip(base,rows):
                left=a['cost'];right=b['cost']
                if left is None or right is None:
                    cnt['both_fail' if left==right else 'newly_solved' if left is None else 'lost']+=1
                else:
                    cnt['better' if left>right else 'worse' if left<right else 'tie']+=1
                    cnt['paired_left']+=left;cnt['paired_right']+=right
            print(name,'pair',dict(cnt),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--models',nargs=2,action='append',required=True)
    p.add_argument('--groups',nargs='+',default=['small','validate'])
    for k,v in [('count',160),('start',3000000),('limit',12),('ceiling',137)]:p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--weight',type=float,default=1.55)
    test(p.parse_args())
