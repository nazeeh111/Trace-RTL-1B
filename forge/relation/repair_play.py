"""Run the same bounded synthesis problems through distance-aware decoders."""
from repair import Policy,torch,Path,sha,signature
from operand import Policy as Base
from cached_switch import Policy as Sparse
from mismatch import Rule
from triangle_transfer import select,check,Counter,write
import json,time,argparse,hashlib,resource

def predict(args,stem,modifier,flag):
    int8=flag=='int8'
    if flag not in ('standard','hide','int8','half','shuffle'):raise ValueError('variant')
    weights=Path(__file__).resolve().parents[1]/'weights'
    if not stem.replace('-','').isalnum():raise ValueError('base')
    base=weights/(stem+'.safetensors')
    if stem=='none':trunk=None
    elif stem.startswith('switch-'):
        trunk=Sparse(base,weights/'wide-scratch-327.safetensors',int8=int8,capacity=args.keep,
                     scale=.5 if flag=='half' else 1.,ablation='shuffle' if flag=='shuffle' else '')
    else:
        if flag in ('shuffle','half'):raise ValueError('requires multiple experts')
        trunk=Base(base,q8=int8)
    receipt=dict(trunk=sha(base) if trunk else None,choice=stem,correction=modifier,flag=flag)
    if modifier.startswith('rule'):
        scale=float(modifier[4:])
        if not 0.<=scale<=5.:raise ValueError('heuristic strength')
        model=Rule(trunk,scale)
    elif modifier=='unchanged':
        if trunk is None:raise ValueError('absent model')
        model=trunk
    else:
        if not modifier.replace('-','').isalnum():raise ValueError('head')
        index=args.models/modifier/'best.safetensors'
        model=Policy(index,trunk,int8=int8,hide=flag=='hide')
        receipt['head']=sha(index)
    return model,receipt,base

def play(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'report.json'
    tasks=select(args.source,args.start,args.stop,args.fold,args.count+args.skip)[args.skip:]
    manifest=hashlib.sha256(''.join(a[0] for a in tasks).encode()).hexdigest()
    spec=dict(manifest=manifest,count=args.count,start=args.start,stop=args.stop,skip=args.skip,
         beam=args.beam,limit=args.limit,split=args.fold,sources=dict(Counter(t[2] for t in tasks)),
         features=signature(),search=sha(Path(__file__)),inference=sha(Path(__file__).with_name('cached_switch.py')))
    report=json.loads(path.read_text()) if path.exists() else dict(spec,arms={})
    if not all(report[k]==v for k,v in spec.items()):raise ValueError('benchmark changed')
    print('manifest',manifest,len(tasks),flush=True)
    seen=set()
    for name,base,mode,variant in args.arm:
        if name in seen or not name.replace('-','').isalnum():raise ValueError('label')
        seen.add(name)
        t=time.process_time()
        policy,metadata,file=predict(args,base,mode,variant)
        loading=time.process_time()-t
        dest=args.out/(name+'.json')
        if name in report['arms']:
            found=report['arms'][name]
            if found['config']!=metadata or found['digest']!=sha(dest):raise ValueError('changed arm')
            continue
        key='c1+'+(str(file) if metadata['trunk'] else 'rule')
        row,raw=check(tasks,key,name,args.beam,'joint',0,args.limit,('contract',1,policy))
        if metadata['trunk'] and row['model']!=metadata['trunk']:raise ValueError('wrong trunk')
        track=getattr(policy,'model',policy)
        if hasattr(track,'visits'):
            row.update(routes=len(track.visits),loads=track.loads,decisions=sum(track.visits.values()))
        write(dest,raw)
        row.update(prepare_cpu=loading,digest=sha(dest),config=metadata,
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_seconds=0)
        report['arms'][name]=row
        write(path,report,2)
        print(name,{k:row.get(k,0) for k in ('solved','cheaper','nominal','joint_solved','expanded','cpu','routes','loads')},flush=True)
        del track,policy

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','models','out'):p.add_argument(key,type=Path)
    for key,default in dict(start=600,stop=1190,skip=0,count=512,beam=4,limit=7,keep=128).items():
        p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--fold',choices=['dev','mixed'],default='mixed')
    p.add_argument('--arm',nargs=4,action='append',required=True)
    play(p.parse_args())
