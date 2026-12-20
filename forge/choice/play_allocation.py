"""Compare extraction, not just train losses, with identical candidate DAGs.

The objective and certificate only refer to the supplied additive prices.
No score in this file is a mapped area result or a timing measurement.
"""
from train_allocation import dataset,write,signature,sha,Path,torch,np,time,json,resource
from allocation import Policy,heuristic,allocate,verify,UNIT,search
from demand import native
from collections import Counter
import argparse,math,hashlib

def baseline(g,steps,penalty):
    plan=np.empty(g.n,np.int32)
    info=np.zeros(6)
    status=native().relax(g.n,g.m,g.start,g.pair,g.roots,g.price,g.pick,
                          steps,1.6,penalty,plan,info)
    if status:raise ValueError('demand reference')
    cost,levels,live=g.actual(plan)
    if abs(cost+penalty*levels-info[-1])>1.e-6:raise ArithmeticError('reference score')
    return plan,dict(selected=int(info[2]),steps=steps)

def evaluate(g,x,mode,policy,steps,penalty):
    price,depth,_=g.actual(g.pick)
    start=price+depth*penalty
    if mode=='incumbent':
        plan,stats=g.pick,dict(steps=0)
    elif mode in ('demand','demand36'):
        plan,stats=baseline(g,36 if mode=='demand36' else steps+1,penalty)
    elif mode in ('lp','mip'):
        from pricing_lp import solve
        plan,stats=solve(g,integer=mode=='mip')
        stats['steps']=None
    else:
        z=policy(g,x) if policy else heuristic(g,x,mode)
        plan,point,stats=search(g,z,steps,penalty)
        bill=allocate(g,point.split)
        stats['integer_bound']=verify(g,bill)
    value,height,mask=g.actual(plan)
    chosen=np.where(mask,plan,-1).astype('<i4')
    total=value+height*penalty
    if stats.get('integer_bound',0)/UNIT>min(value,price)+1.e-6:
        raise ArithmeticError('invalid lower bound')
    if 'objective' in stats and abs(stats['objective']-total)>1.e-6:raise ArithmeticError('search loss')
    stats.update(raw=value,depth=height,objective=total,reference=start,retained=min(start,total),
                 price=value if total<start else price,initial=price,initial_depth=depth,
                 plan=hashlib.sha256(chosen.tobytes()).hexdigest()[:16])
    return stats

def summarize(rows,n):
    sums=Counter()
    for r in rows:
        v=r['reference']
        d=r['retained']
        p=r['initial']
        sums.update(used=1,reference=v,objective=d,unfiltered=r['objective'],
                    wins=int(d<v-1.e-7),losses_raw=int(r['objective']>v+1.e-7),
                    fraction=1.-d/v,initial=p,price=r['price'],cpu=r['cpu'])
        if 'first_bound' in r:
            f=r['first_price']+r['first_depth']*.14
            sums.update(first=f,first_wins=int(f<v-1.e-7),first_losses=int(f>v+1.e-7),
                        first_bound=r['first_bound'],bound=r['bound'],first_fraction=1.-min(v,f)/v)
        if 'integer_bound' in r:
            sums.update(certified=r['integer_bound']/UNIT,checked=1)
        if 'optimum' in r:
            sums.update(optimum=r['optimum'],solved=1,nonintegral=int(r['fractional']>0))
    if 'certified' in sums and sums['checked']==len(rows):sums['tightness']=sums['certified']/sums['initial']
    sums.update(groups=n,unchanged_empty=n-len(rows),all_improvement=sums['fraction']/n)
    return dict(sums)

def methods(args):
    for k in args.controls:yield k,k,None,''
    for model in args.names:
        if not model.replace('-','').isalnum():raise ValueError(model)
        if not (args.models/model/'report.json').exists():raise ValueError('training incomplete')
        for variant in (('best','initial','int8','mask') if model==args.primary else ('best',)):
            name=model+('-'+variant if variant!='best' else '')
            path=args.models/model/('initial.safetensors' if variant=='initial' else 'best.safetensors')
            yield name,'learned',Policy(path,variant=='int8',variant=='mask'),sha(path.read_bytes())

def run(args):
    torch.set_num_threads(1)
    if not 1<=args.steps<=100:raise ValueError('iterations')
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'report.json'
    t,w=time.process_time(),time.monotonic()
    data,meta=dataset(args)
    fold='dev' if args.preview else args.fold
    cases=data[fold]
    spec=dict(data=meta,code=sha(Path(__file__).read_bytes()),features=signature(),fold=fold,
              solver=sha(Path(__file__).with_name('pricing_lp.py').read_bytes()),
              steps=args.steps,penalty=.14,unit=UNIT,groups=meta['stats'][fold]['groups'])
    report=json.loads(path.read_text()) if path.exists() else dict(spec,arms={},load=[time.process_time()-t,time.monotonic()-w])
    if not all(report.get(k)==v for k,v in spec.items()):raise ValueError('benchmark changed')
    print('split',fold,'usable',len(cases),'total',spec['groups'],'manifest',meta['manifest'],flush=True)
    for key,mode,policy,digest in methods(args):
        raw=args.out/(key+'.json')
        if key in report['arms']:
            old=report['arms'][key]
            if old['weights']!=digest or sha(raw.read_bytes())!=old['sha256']:raise ValueError('changed arm')
            continue
        rows=[]
        t,w=time.process_time(),time.monotonic()
        for seed,g,x,inc in cases:
            a=time.process_time()
            r=evaluate(g,x,mode,policy,args.steps,spec['penalty'])
            rows.append(dict(seed=seed,cpu=time.process_time()-a,**r))
        info=summarize(rows,spec['groups'])
        raw.with_suffix('.part').write_text(json.dumps(rows,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
        raw.with_suffix('.part').replace(raw)
        info.update(weights=digest,sha256=sha(raw.read_bytes()),cpu_wall=[time.process_time()-t,time.monotonic()-w],
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_seconds=0)
        report['arms'][key]=info
        write(path,report)
        print(key,{k:round(info[k],6) for k in ('objective','wins','price','first_wins','tightness',
              'all_improvement','solved','nonintegral','cpu') if k in info},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','models','out'):p.add_argument(k,type=Path)
    p.add_argument('--steps',type=int,default=10)
    p.add_argument('--preview',type=int,default=0)
    p.add_argument('--fold',choices=['dev','mixed'],default='mixed')
    p.add_argument('--controls',nargs='*',default=['incumbent','equal','flow','active','derivative','demand','demand36','lp','mip'])
    p.add_argument('--primary',default='message-47')
    p.add_argument('--names',nargs='*',default=[f'{m}-{s}' for s in (47,315,962) for m in ('message','local','imitation','topology')])
    run(p.parse_args())
