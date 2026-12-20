"""Test distance-weighted branching with fixed beam width and a policy replay."""
from forecast import Forecast,dispatch
from repair_play import (predict,torch,sha,signature,Counter,Path,json,check,select,
                          write,hashlib,argparse,time,resource)

def run(args):
    torch.set_num_threads(1)
    a=args
    root=Path(__file__).parent
    models=Path(a.models)
    tasks=select(a.source,a.start,a.stop,a.fold,a.count+a.skip)[a.skip:]
    manifest=hashlib.sha256(''.join(r[0] for r in tasks).encode()).hexdigest()
    identity=dict(manifest=manifest,count=len(tasks),split=a.fold,beam=a.beam,skip=a.skip,limit=a.limit,
                  sources=dict(Counter(r[2] for r in tasks)),start=a.start,stop=a.stop,features=signature(),
                  code={k:sha(root/k) for k in ['forecast.py','forecast_play.py','trial.py','shrink.py','repair_play.py']})
    a.out.mkdir(parents=True,exist_ok=True)
    report=a.out/'report.json'
    data=json.loads(report.read_bytes()) if report.is_file() else dict(identity,arms={})
    if any(data[k]!=v for k,v in identity.items()) or a.count!=len(tasks):raise ValueError('panel')
    for name,trunk,head,method,weight in a.arm:
        if not name.replace('-','').isalnum():raise ValueError('label')
        if not head.replace('-','').isalnum() or not (models/head/'report.json').exists():
            raise ValueError('finished training required')
        t=time.process_time()
        base,stamp,path=predict(a,trunk,head,'standard')
        controller=Forecast(base,weight=float(weight),mode=method)
        stamp.update(weight=float(weight),method=method)
        f=a.out/(name+'.json')
        if name in data['arms']:
            prior=data['arms'][name]
            if prior['config']!=stamp or sha(f)!=prior['digest']:raise ValueError('stale arm')
            continue
        loading=time.process_time()-t
        cfg=('contract',1,controller)
        key='c1+'+str(path)
        row,ans=check(tasks,key,name,a.beam,'joint',0,a.limit,cfg,resolver=dispatch)
        if row['model']!=stamp['trunk'] or controller.statistics['predictions']!=row['expanded']:
            raise ArithmeticError('decoder accounting')
        if float(weight)==0:
            replay,ref=check(tasks,key,name,a.beam,'joint',0,a.limit,('contract',1,base))
            if ref!=ans or replay['expanded']!=row['expanded']:raise ArithmeticError('different neutral search')
            row['neutral_replay_cpu']=replay['cpu']
            row['same_as_baseline']=True
        write(f,ans)
        row.update(prepare_cpu=loading,digest=sha(f),config=stamp,statistics=dict(controller.statistics),
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_seconds=0)
        data['arms'][name]=row
        write(report,data,2)
        print(name,{k:row.get(k,0) for k in ('solved','cheaper','nominal','expanded','cpu','statistics')},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','models','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=600,stop=1190,count=512,skip=0,beam=4,limit=7,keep=48).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--fold',choices=['dev','mixed'],default='mixed')
    p.add_argument('--arm',nargs=5,action='append',required=True)
    run(p.parse_args())
