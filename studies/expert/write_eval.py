"""Matched one-pass and bounded recomputation of whole programs.

With fan=1 the first compatible gate is committed permanently. No
attempt rolls back a gate. Further arms use the same decoder with
bounded backtracking. The CPU cap is per problem in the C++ writer and
includes neural inference. Python setup and independent verification
are measured separately. Late answers count as failures.
"""
from author import (MODES,Runtime,restore,propose,check,code as author_code,
                    np,Path,sha,time,json)
from switch_data import batches
from corpus import identity,read
from package import sha as file_sha
from collections import Counter,defaultdict
from phase import map_all,replay
import argparse
import random
import resource
import torch
import hashlib
import gzip


def code():return sha(Path(__file__).read_bytes()+author_code().encode())


def experiment(groups,mode,net,b,seed):
    t=time.process_time()
    w=time.monotonic()
    stats=Counter()
    details={}
    rng=random.Random(seed)
    items=[]
    for n,rows in sorted(groups.items()):
        ids=list(range(len(rows)))
        rng.shuffle(ids)
        for i in range(0,len(ids),128):items.append((n,[rows[k] for k in ids[i:i+128]]))
    rng.shuffle(items)
    for n,block in items:
        problems=[row[2] for row in block]
        answers=propose(problems,[7]*len(block),mode,net,**b)
        for (tag,seed,p,org),(a,row) in zip(block,answers,strict=True):
            stats.update(row)
            stats['trials']+=1
            info=None
            if a is not None:
                stats['gates']+=len(a.gates)
                if b['fan']==1 and not b['iterate']:
                    check(row['compatible']==len(a.gates),'rollback on direct arm')
                info=[a.gates,a.roots]
                stats['shorter']+=int(len(a.gates)<len(org.gates))
                stats['longer']+=int(len(a.gates)>len(org.gates))
            details[tag]=[seed,row['transitions'],row['calls'],row['cut'],row['timeout'],row['nanoseconds'],info]
    check(len(details)==stats['trials'],'duplicate')
    return dict(records=details,metrics=dict(stats),cpu=time.process_time()-t,wall=time.monotonic()-w)


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.process_time()
    w=time.monotonic()
    check(1<=args.count<=3072 and args.repeats>=1 and args.steps,'configuration')
    groups=defaultdict(list)
    m=hashlib.sha256()
    for key,parent,kind,body in batches(args.source,1190,'dev',args.count):
        p,org=read(body)
        check(key==identity(p),'case')
        groups[len(p.inputs)].append((key,parent,p,org))
        m.update(repr((key,parent,body)).encode())
    check(sum(map(len,groups.values()))==args.count,'partial source')
    configs={}
    for name in args.steps:
        direct=name=='direct'
        iterative=name.startswith('deep')
        micros=int(name[4:]) if iterative else int(name[4:]) if name.startswith('time') else 0
        check(direct or name in ('retry','exactorder') or micros>0,'schedule')
        configs[name]=dict(fan=1 if direct else args.fan,iterate=iterative or name=='exactorder',
                            micros=micros,cap=args.cap)
    models={}
    options={}
    for item in args.arms:
        label,method=item.split('=',1)
        mode,_,path=method.partition('@')
        check(mode in MODES and label.isalnum() and label not in options,'arm name')
        digest=file_sha(Path(path)) if path else None
        if digest and digest not in models:models[digest]=Runtime(restore(Path(path))[0])
        check(bool(digest)==(MODES[mode]>=2),'checkpoint request')
        options[label]=(mode,digest)
    args.out.mkdir(parents=True,exist_ok=True)
    config=dict(checksum=code(),data=m.hexdigest(),n=args.count,seed=args.seed,arms=options,
                steps=configs,repeats=args.repeats)
    rows={}
    for repeat in range(args.repeats):
        for step,b in configs.items():
            order=list(options)
            random.Random(args.seed+repeat).shuffle(order)
            for label in order:
                mode,digest=options[label]
                path=args.out/(step+'-'+label+'-'+str(repeat)+'.json.gz')
                request=dict(config=config,arm=label,budget=step,repeat=repeat)
                if path.exists():
                    report=json.loads(gzip.decompress(path.read_bytes()))
                    check(report['request']==json.loads(json.dumps(request)),'experiment changed')
                else:
                    report=experiment(groups,mode,models.get(digest),b,args.seed+repeat)
                    report['request']=request
                    tmp=path.with_suffix('.partial')
                    tmp.write_bytes(gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False,
                                                 separators=(',',':')).encode(),compresslevel=4,mtime=0))
                    tmp.replace(path)
                view={k:v for k,v in report.items() if k!='records' and k!='request'}
                rows[path.name]=dict(**view,sha=file_sha(path))
                y=view['metrics']
                print(step,label,repeat,y['accepted'],y.get('shorter',0),y.get('longer',0),
                    y['timeout'],y['transitions'],y['calls'],round(y['nanoseconds']/1e9,4),round(view['cpu'],3))
    summary=dict(config=config,results=rows,cpu=time.process_time()-t,wall=time.monotonic()-w,
                 peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    (args.out/'report.json').write_text(json.dumps(summary,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--steps',nargs='+',default=['direct','retry','exactorder','time500','deep500'])
    for key,v in dict(count=512,repeats=1,cap=32768,fan=6,seed=328).items():
        p.add_argument('--'+key,type=int,default=v)
    run(p.parse_args())
