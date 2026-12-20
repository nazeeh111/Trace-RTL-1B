"""Compare complete trajectories under learned, ablated and retrained heads."""
from relay import Policy,STEMS,signature,read,sha,Path,torch
from ensemble_cache import Sparse,Base,digest
from triangle_transfer import write,select,check,Counter
import argparse,resource,time,json

def trials(a):
    if not a.skip_baselines:
        for key in ('compact','sparse','base'):yield key,None,''
    for seed in a.seeds:
        for arch in a.methods:
            name=arch+'-'+str(seed)
            yield name,name,''
            if seed==317 and arch=='delta':
                for k in a.interventions:yield name+'-'+k,name,k

def run(a):
    torch.set_num_threads(1)
    files=[a.weights/(n+'.safetensors') for n in STEMS]
    models=dict(zip(STEMS,map(sha,files),strict=True))
    tasks=select(a.source,a.start,a.stop,a.fold,a.count+a.skip)[a.skip:]
    if len(tasks)!=a.count or a.count<1:raise ValueError('panel')
    stamp=digest(''.join(t[0] for t in tasks).encode())
    identity=dict(manifest=stamp,models=models,count=a.count,beam=a.beam,limit=a.limit,split=a.fold,
                  start=a.start,stop=a.stop,skip=a.skip,features=signature(),code=sha(Path(__file__)),
                  sources=dict(Counter(t[2] for t in tasks)))
    a.out.mkdir(exist_ok=True,parents=True)
    report=a.out/'report.json'
    body=json.loads(report.read_text()) if report.exists() else dict(identity,arms={})
    if any(body.get(k)!=v for k,v in identity.items()):raise ValueError('changed panel')
    for key,model,experiment in trials(a):
        path=a.out/(key+'.json')
        head=None
        if model:
            folder=a.models/model
            if not (folder/'report.json').is_file():raise ValueError('unfinished fit '+model)
            f=folder/'best.safetensors'
            if read(f)[0]['sources']!=models:raise ValueError('model hashes')
            head=sha(f)
        if key in body['arms']:
            row=body['arms'][key]
            if (row['head'],row['digest'])!=(head,sha(path)):raise ValueError('changed experiment')
            continue
        t=time.process_time();w=time.monotonic()
        j={'base':0,'compact':1}.get(key,2)
        if j<2:player=Base(files[j])
        else:
            int8=experiment=='int8'
            off=(model and model.split('-')[0] in ('shared','blind')) or experiment=='off'
            route='off' if off else 'shuffle' if experiment=='shuffle' else ''
            player=Sparse(files[2],files[0],int8=int8,ablation=route,capacity=a.capacity)
            if model:
                change=experiment if experiment in ('erase','off','hide') else ''
                player=Policy(f,player,files[1],int8=int8,ablation=change)
        setup=time.process_time()-t
        row,answers=check(tasks,'c1+'+str(files[j]),key,a.beam,'joint',0,a.limit,('contract',1,player))
        if row['model']!=models[STEMS[j]]:raise ValueError('policy identity')
        net=getattr(player,'model',player)
        if hasattr(net,'visits'):
            row.update(routes=len(net.visits),loads=net.loads,decisions=sum(net.visits.values()))
        write(path,answers)
        row.update(prepare_cpu=setup,head=head,digest=sha(path),ablation=experiment,
                   statistics=dict(getattr(player,'statistics',{})),gpu_seconds=0,
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   wall_with_setup=time.monotonic()-w)
        body['arms'][key]=row
        write(report,body,2)
        print(key,{k:row.get(k,0) for k in ('solved','cheaper','nominal','cpu','decisions','statistics')},flush=True)
        del player,net

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','models','out'):p.add_argument(name,type=Path)
    p.add_argument('--weights',type=Path,default=Path(__file__).resolve().parents[1]/'weights')
    for k,v in dict(start=600,stop=1190,skip=0,count=512,limit=7,beam=4,capacity=96).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--fold',choices=['mixed','dev'],default='mixed')
    p.add_argument('--skip-baselines',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=[317,603,997])
    for name,choices in [('methods',['delta','shared','pure','output','hide']),
                         ('interventions',['off','shuffle','erase','int8','hide'])]:
        p.add_argument('--'+name,nargs='+',default=choices,choices=choices)
    run(p.parse_args())
