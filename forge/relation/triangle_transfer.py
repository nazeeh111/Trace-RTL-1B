"""Program-level transfer of the exact short-completion teacher.

Every method has the same beam, maximum length and complete relation.
Reuse a saved arm only if both model identities and the output digest agree.
"""
from triangle import Policy,sha,torch,Path
from operand import Policy as Base
from trial import select,check
from collections import Counter
import argparse,hashlib,json,resource,time

def write(p,obj,indent=None):
    temp=p.with_suffix('.partial')
    temp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=indent,
                               separators=(',',':') if indent is None else None)+'\n')
    temp.replace(p)

def play(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'report.json'
    tasks=select(args.source,args.start,args.stop,'mixed',args.count)
    marker=hashlib.sha256(''.join(r[0] for r in tasks).encode()).hexdigest()
    meta=dict(base=sha(args.base),count=args.count,manifest=marker,start=args.start,stop=args.stop,
              split='mixed',sources=dict(Counter(r[2] for r in tasks)),beam=args.beam,limit=args.limit,
              code=sha(Path(__file__)))
    print('inputs',meta,flush=True)
    report=json.loads(path.read_text()) if path.exists() else dict(meta,arms={})
    if any(report[k]!=v for k,v in meta.items()):raise ValueError('different benchmark')
    arms=[('base',args.base,'unchanged'),('base-int8',args.base,'int8')]
    for seed in args.seeds:
        for mode in args.modes:
            tag=mode+'-'+str(seed)
            if not tag.replace('-','').isalnum():raise ValueError('label')
            ck=args.models/tag/'best.safetensors'
            arms.append((tag,ck,'normal'))
            if mode=='exact':
                arms.extend([('mask-'+str(seed),ck,'mask'),('int8-'+str(seed),ck,'int8')])
    names=set()
    for name,ck,kind in arms:
        if name in names:raise ValueError('label')
        names.add(name)
        dst=args.out/(name+'.json')
        ident=sha(ck)
        if name in report['arms']:
            old=report['arms'][name]
            if old['model']!=ident or old['mode']!=kind or sha(dst)!=old['digest']:
                raise ValueError('arm changed')
            continue
        t=time.process_time()
        net=Base(args.base,q8=kind=='int8')
        if ck!=args.base:
            net=Policy(ck,net,mask=kind=='mask',int8=kind=='int8')
            if net.meta['source']!=meta['base']:raise ArithmeticError('wrong base')
        elapsed=time.process_time()-t
        record,rows=check(tasks,'c1+'+str(ck),name,args.beam,'joint',0,args.limit,('contract',1,net))
        if record['model']!=ident:raise ArithmeticError('identity')
        write(dst,rows)
        report['arms'][name]=dict(record,mode=kind,digest=sha(dst),prepare_cpu=elapsed,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write(path,report,2)
        print(name,record,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','base','models','out'):p.add_argument(key,type=Path)
    for key,default in dict(start=600,stop=1190,count=512,beam=4,limit=7).items():
        p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--seeds',nargs='+',type=int,default=[137,542,920])
    p.add_argument('--modes',nargs='+',default=['exact','witness','local','short'])
    play(p.parse_args())
