"""Matched-budget recovery experiment, including fixed and frozen search."""
from lesson import snapshot
from corpus import read,identity
from search import solve,restricted,configure,torch
from specification import Solution
import json,time,resource,hashlib,argparse
from collections import Counter
from statistics import mean
from pathlib import Path

def select(source,start,stop,fold,count):
    raw=[(k,seed,kind,row) for k,seed,kind,q,row in snapshot(source,stop) if seed>=start and q==fold]
    data=[]
    for key,seed,kind,row in sorted(raw)[:count]:
        p,a=read(row)
        if identity(p)!=key:raise ArithmeticError('identity')
        if fold=='mixed' and kind not in ('blend','mix'):raise ArithmeticError('wrong family')
        data.append((key,seed,kind,p,a))
    if len(data)<count:raise ValueError('insufficient examples')
    return data

def check(data,path,arm,beam,variant,extra,limit,net=None,*,resolver=solve):
    if net is None:net=configure(path)
    requests=[(restricted(p,a.run(p),variant),min(limit,len(a.gates))) for _,_,_,p,a in data]
    c=time.process_time();w=time.monotonic()
    programs,states=resolver(requests,net,beam=beam,limit=limit,extra=extra)
    summary=Counter()
    rows=[]
    original=achieved=0
    for (key,seed,kind,p,a),candidates,n in zip(data,programs,states):
        cost=a.charge()
        result=candidates[0].verify(p) if candidates else None
        joint=not p.cartesian()
        score=cost
        if joint:summary['coupled']+=1
        if result:
            score=result.charge()
            summary['solved']+=1
            summary['cheaper']+=int(score<cost)
            summary['equal']+=int(score==cost)
            summary['worse']+=int(score>cost)
            summary['joint_solved']+=int(joint)
            if not restricted(p,a.run(p),'individual').valid(*result.run(p)):
                summary['mutual']+=1
                summary['mutual_cheaper']+=int(cost>score)
        rows.append([key,seed,cost,score,n,[list(result.gates),result.roots] if result else None])
        original+=cost
        achieved+=min(cost,score)
    summary.update(dict(expanded=sum(states),n=len(data),cost=original,retained=achieved))
    spec=path.split('+',1)[-1].split(':',1)[-1]
    return dict(**summary,model=hashlib.sha256(Path(spec).read_bytes()).hexdigest() if Path(spec).is_file() else path,
                beam=beam,extra=extra,contraction=path[:2] if path[2:3]=='+' else None,relation=variant,limit=limit,nominal=round(1-achieved/original,7),
                cpu=round(time.process_time()-c,4),wall=round(time.monotonic()-w,4)),rows

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    data=select(args.source,args.start,args.stop,args.split,args.count)
    marker=hashlib.sha256(''.join(r[0] for r in data).encode()).hexdigest()
    record=dict(count=args.count,manifest=marker,split=args.split,start=args.start,stop=args.stop,
                sources=dict(Counter(r[2] for r in data)),arms={})
    print('selection',marker,record['sources'],flush=True)
    for name,path,width,variant in args.arm:
        if not name.replace('-','').isalnum() or name in record['arms']:raise ValueError('label')
        row,full=check(data,path,name,int(width),variant,args.extra,args.limit)
        print(name,row,flush=True)
        record['arms'][name]=row
        record['maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (args.out/(name+'.json')).write_text(json.dumps(full,separators=(',',':'))+'\n')
        tmp=args.out/'report.tmp'
        tmp.write_text(json.dumps(record,indent=2)+'\n')
        tmp.replace(args.out/'report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--arm',action='append',required=True,nargs=4)
    p.add_argument('--split',choices=['dev','mixed'],default='mixed')
    for key,val in dict(start=0,stop=60,count=512,limit=7,extra=0).items():p.add_argument('--'+key,type=int,default=val)
    run(p.parse_args())
