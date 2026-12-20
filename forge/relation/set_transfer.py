"""Frozen operand-level adaptation versus matched controls and knockouts."""
from set_policy import Policy,code,sha,torch
from set_cache import open_db
from trial import select,check
from rollout import digest,write
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,time,resource

def run(args):
    torch.set_num_threads(1)
    cache=open_db(args.cache,True)
    data=select(args.source,args.start,args.stop,'mixed',args.count)
    manifest=hashlib.sha256(''.join(k for k,*_ in data).encode()).hexdigest()
    settings=dict(start=args.start,stop=args.stop,count=args.count,beam=args.beam,limit=args.limit)
    meta=dict(manifest=manifest,split='mixed',settings=settings,sources=Counter(q[2] for q in data),
              implementation=code(),scratch=sha(args.initial))
    args.out.mkdir(parents=True,exist_ok=True)
    report=args.out/'report.json'
    if report.exists():
        result=json.loads(report.read_text())
        if any(result[k]!=v for k,v in meta.items()):raise ValueError('mixed data changed')
    else:result=dict(meta,arms={})
    for name,path,mode in args.arm:
        if not name.replace('-','').isalnum():raise ValueError('name')
        q8=mode=='int8'
        dest=args.out/(name+'.json')
        if name in result['arms']:
            r=result['arms'][name]
            if (r['model']!=sha(path) or r['ablation']!=mode or r['receipt']!=sha(dest)):
                raise ValueError('changed set evaluation')
            continue
        t=time.process_time();w=time.monotonic()
        net=Policy(path,args.initial,mode='normal' if q8 else mode,q8=q8,cache=cache)
        net.begin([p for k,s,f,p,a in data])
        setup=[time.process_time()-t,time.monotonic()-w]
        row,output=check(data,path,name,args.beam,'joint',0,args.limit,('contract',1,net))
        write(dest,output)
        row.update(receipt=sha(dest),ablation=mode,setup=setup,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result['arms'][name]=row
        print(name,row.get('solved',0),row.get('cheaper',0),row.get('nominal',0),row['cpu'],flush=True)
        write(report,result)
    cache.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','cache','initial','out'):p.add_argument(key,type=Path)
    for key,value in dict(start=600,stop=1190,count=512,beam=4,limit=7).items():
        p.add_argument('--'+key,type=int,default=value)
    p.add_argument('--arm',action='append',required=True,nargs=3)
    run(p.parse_args())
