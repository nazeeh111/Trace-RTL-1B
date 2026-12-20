"""A stronger, bounded symbolic control on the identical task panel."""
from repair_play import (predict,torch,sha,signature,Counter,Path,json,check,select,
                          write,hashlib,argparse,time,resource)
from endgame import Guide

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    results=args.out/'report.json'
    rows=select(args.source,args.start,args.stop,args.fold,args.count+args.skip)[args.skip:]
    manifest=hashlib.sha256(''.join(r[0] for r in rows).encode()).hexdigest()
    meta=dict(count=len(rows),manifest=manifest,split=args.fold,start=args.start,stop=args.stop,skip=args.skip,
              beam=args.beam,limit=args.limit,features=signature(),sources=dict(Counter(r[2] for r in rows)),
              code={k:sha(Path(__file__).with_name(k)) for k in ['endgame.py','endgame_play.py',
                'shrink.py','suffix.cpp','completions.py','repair_play.py','cached_switch.py']})
    record=json.loads(results.read_text()) if results.exists() else dict(meta,arms={})
    if len(rows)!=args.count or not all(record[k]==v for k,v in meta.items()):raise ValueError('panel')
    print('selection',manifest,len(rows),flush=True)
    for name,trunk,head,variant,code in args.arm:
        if not name.replace('-','').isalnum() or code not in ['10','02','03','12','13','22','23']:
            raise ValueError('label')
        t=time.process_time()
        if trunk=='contract':
            if head!='unchanged' or variant!='standard':raise ValueError('analytic control')
            model,identity,path='contract',dict(trunk='contract'),'contract'
        else:model,identity,path=predict(args,trunk,head,variant)
        contraction,depth=map(int,code)
        if depth:model=Guide(model,depth)
        identity.update(lookahead=depth,contraction=contraction)
        load=time.process_time()-t
        out=args.out/(name+'.json')
        if name in record['arms']:
            match=record['arms'][name]
            if match['config']!=identity or match['digest']!=sha(out):raise ValueError('mismatched arm')
            continue
        key=f'c{contraction}+'+str(path)
        data,raw=check(rows,key,name,args.beam,'joint',0,args.limit,('contract',contraction,model))
        if trunk!='contract' and data['model']!=identity['trunk']:raise ArithmeticError('trunk digest')
        write(out,raw)
        data.update(prepare_cpu=load,digest=sha(out),config=identity,statistics=dict(getattr(model,'statistics',{})),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_seconds=0)
        record['arms'][name]=data
        write(results,record,2)
        print(name,{k:data.get(k,0) for k in ('solved','cheaper','nominal','joint_solved','expanded','cpu','statistics')},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','models','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=600,stop=1190,count=512,skip=0,beam=4,limit=7,keep=128).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--fold',choices=['dev','mixed'],default='mixed')
    p.add_argument('--arm',nargs=5,action='append',required=True)
    run(p.parse_args())
