"""Run the cross-scale program study with both retraining and intervention."""
from arbitrate import Policy,STEMS,signature,read,sha,Path,torch
from ensemble_cache import Sparse,Base,digest
from triangle_transfer import write,select,check,Counter
import argparse,resource,time,json

def arms(args):
    for name in ('base','compact','sparse'):yield name,None,''
    for seed in args.seeds:
        for method in args.methods:
            label=method+'-'+str(seed)
            yield label,label,''
            if seed==191 and method=='full':
                for option in ('off','hide','shuffle','int8','average'):
                    yield label+'-'+option,label,option

def run(args):
    torch.set_num_threads(1)
    files=[args.weights/(k+'.safetensors') for k in STEMS]
    weights=dict(zip(STEMS,map(sha,files),strict=True))
    jobs=select(args.source,args.start,args.stop,args.fold,args.count+args.skip)[args.skip:]
    manifest=digest(''.join(r[0] for r in jobs).encode())
    meta=dict(manifest=manifest,models=weights,count=args.count,beam=args.beam,
              limit=args.limit,split=args.fold,start=args.start,stop=args.stop,skip=args.skip,
              features=signature(),code=sha(Path(__file__)),sources=dict(Counter(r[2] for r in jobs)))
    args.out.mkdir(exist_ok=True,parents=True)
    dst=args.out/'report.json'
    record=json.loads(dst.read_text()) if dst.exists() else dict(meta,arms={})
    if len(jobs)!=args.count or any(record[k]!=v for k,v in meta.items()):raise ValueError('different panel')
    print('panel',manifest,len(jobs),flush=True)
    for name,selected,action in arms(args):
        ckpt=None
        if selected:
            ckpt=args.models/selected/'best.safetensors'
            if not (ckpt.parent/'report.json').exists():raise ValueError('training unfinished')
            if read(ckpt)[0]['sources']!=weights:raise ValueError('trunk hashes')
        ident=sha(ckpt) if ckpt else None
        path=args.out/(name+'.json')
        if name in record['arms']:
            prior=record['arms'][name]
            if prior['head']!=ident or sha(path)!=prior['digest']:raise ValueError('changed results')
            continue
        t=time.process_time()
        index={'base':0,'compact':1}.get(name,2)
        if index!=2:policy=Base(files[index])
        else:
            noexpert=selected and selected.split('-')[0] in ('compact','nosparse')
            bypass='off' if noexpert or action=='off' else 'shuffle' if action=='shuffle' else ''
            policy=Sparse(files[2],files[0],int8=action=='int8',ablation=bypass,capacity=args.capacity)
            if ckpt:policy=Policy(ckpt,policy,files[1],int8=action=='int8',ablation=action if action in ('off','average','hide') else '')
        setup=time.process_time()-t
        result,raw=check(jobs,'c1+'+str(files[index]),name,args.beam,'joint',0,args.limit,('contract',1,policy))
        if result['model']!=weights[STEMS[index]]:raise ValueError('trunk')
        model=getattr(policy,'model',policy)
        if hasattr(model,'visits'):
            result.update(routes=len(model.visits),loads=model.loads,decisions=sum(model.visits.values()))
        write(path,raw)
        result.update(prepare_cpu=setup,head=ident,digest=sha(path),ablation=action,
            statistics=dict(getattr(policy,'statistics',{})),gpu_seconds=0,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(name,{k:result.get(k,0) for k in ('solved','cheaper','nominal','cpu','decisions','statistics')},flush=True)
        record['arms'][name]=result
        write(dst,record,2)
        del model,policy
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','models','out'):p.add_argument(k,type=Path)
    p.add_argument('--weights',type=Path,default=Path(__file__).resolve().parents[1]/'weights')
    for k,v in dict(start=600,stop=1190,skip=0,count=512,limit=7,beam=4,capacity=128).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--fold',choices=['mixed','dev'],default='mixed')
    p.add_argument('--seeds',nargs='+',type=int,default=[191,511,783])
    p.add_argument('--methods',nargs='+',choices=['full','nosparse','compact','sparse','blend','prior'],
                   default=['full','nosparse','compact','sparse','blend','prior'])
    run(p.parse_args())
