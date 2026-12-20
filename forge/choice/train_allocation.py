"""Fit a graph network by differentiating a lower bound on extraction cost.

The SAT-aligned input graphs supply no expert assignment. Only the
imitation control is trained on the decisions of an existing solver.
"""
from allocation import (Network,KIND,signature,Graph,features,batch,version,sha,
                        read,quantize_model,Path,torch,np)
from contexts import unpack,Counter,time,sqlite3,json,resource,shutil
from package import store
from torch import nn
from collections import defaultdict
import argparse,math,random

def write(path,data,raw=False):
    tmp=path.with_suffix('.new')
    if raw:torch.save(data,tmp)
    else:tmp.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def dataset(args):
    items={k:[] for k in ('fit','dev','mixed')}
    stamp=[];stats=defaultdict(Counter)
    with sqlite3.connect(f'file:{args.data}?mode=ro',uri=True,timeout=90) as db:
        v,source,model,stop=db.execute('select * from meta').fetchone()
        if v!=version():raise ValueError('graph generator')
        end=args.preview or stop
        high=-1
        for idx,fold,kind,k,b in db.execute('select seed,fold,kind,k,data from items where seed<? order by seed',(end,)).fetchall():
            high=idx
            if sha(b)!=k or (kind in ('mix','blend'))!=(fold=='mixed'):raise ValueError('split')
            stamp.append((idx,fold,kind,k))
            stats[fold].update(groups=1)
            if not b:continue
            g=Graph(unpack(b))
            if not g.k:continue
            x=features(g)
            inc,_,_=g.actual(g.pick)
            items[fold].append((idx,g,x,inc))
            stats[fold].update(usable=1,links=g.k,definitions=g.m,nodes=g.n,
                shared=int((np.bincount(g.source)>1).sum()))
    if high!=end-1 or not all(items.values()):raise ValueError('missing data')
    meta=dict(version=v,source=source,model=model,end=end,preview=bool(args.preview),
              stats=dict(stats),manifest=sha(repr(stamp).encode()))
    return items,meta

def schedule(data,size,seed=None):
    indices=list(range(len(data)))
    if seed is not None:random.Random(seed).shuffle(indices)
    for start in range(0,len(indices),size):
        yield [data[i] for i in indices[start:start+size]]

def predict(net,rows,mask=False):
    return net(*batch([(g,x) for _,g,x,_ in rows]),mask)

def loss(net,rows,tau):
    logits=predict(net,rows)
    cursor=0
    grad=[]
    values=logits.detach().numpy()
    for seed,g,x,inc in rows:
        data=values[cursor:cursor+g.k]
        cursor+=g.k
        if net.mode=='imitation':
            # Cross entropy against uniform apportionment among the
            # parents actually using this child in the reference plan.
            p=g.evaluate(data).split
            hit=x[:,9].astype(float)
            count=np.bincount(g.source,weights=hit,minlength=g.n)
            take=count[g.source]
            delta=np.where(take>0,p-hit/np.maximum(take,1.),0.)
        else:
            delta=-g.evaluate(data,tau).gradient
        grad.append(delta*(100./inc))
    # Vector-Jacobian product. The measured prices, topology and
    # heuristic incumbent are constants independent of network parameters.
    slope=torch.from_numpy(np.concatenate(grad)).float()/len(rows)
    return (slope*logits).sum()

@torch.inference_mode()
def assess(net,examples,size,mask=False):
    net.eval()
    total=Counter()
    for rows in schedule(examples,size):
        values=predict(net,rows,mask).numpy()
        cursor=0
        for i,g,x,inc in rows:
            info=g.evaluate(values[cursor:cursor+g.k])
            cursor+=g.k
            upper,_,_=g.actual(info.pick)
            if info.bound>min(upper,inc)+1.e-7:raise ArithmeticError('weak duality')
            total.update(n=1,reference=inc,bound=info.bound,relative=info.bound/inc,
                   induced=upper,retained=min(inc,upper),wins=int(upper<inc-1.e-7))
    return dict(total,ratio=total['relative']/total['n'],total_ratio=total['bound']/total['reference'])

def fit(args,data,meta,load,seed,mode,out):
    torch.manual_seed(seed)
    config=dict(width=args.width,mode=mode)
    model=Network(**config)
    model.calibrate(torch.from_numpy(np.concatenate([x[::7] for _,g,x,_ in data['fit']])))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.02,betas=(.9,.99),foreach=False)
    out.mkdir(exist_ok=True,parents=True)
    recovery=out/'step.pt'
    recipe=dict(kind=KIND,config=config,seed=seed,epochs=args.epochs,lr=args.lr,batch=args.batch,
                data=meta['manifest'],features=signature(),code=sha(Path(__file__).read_bytes()),
                parameters=sum(p.numel() for p in model.parameters()))
    best=None;epoch=pos=count=0;track=[];prior=[0.,0.]
    if recovery.exists():
        ck=torch.load(recovery,weights_only=True,map_location='cpu')
        if ck['config']!=recipe:raise ValueError('resume')
        model.load_state_dict(ck['state']);opt.load_state_dict(ck['opt'])
        epoch,pos,count=ck['cursor'];track=ck['track'];prior=ck['time'];best=ck['best']
        print('recovered',mode,seed,count,flush=True)
    else:store(out/'initial.safetensors',model.state_dict(),dict(recipe,epoch=0))
    t=time.process_time();w=time.monotonic()
    def elapsed():return [prior[0]+time.process_time()-t,prior[1]+time.monotonic()-w]
    def save():
        write(recovery,dict(config=recipe,state=model.state_dict(),opt=opt.state_dict(),
               cursor=(epoch,pos,count),time=elapsed(),best=best,track=track),True)
    while epoch<args.epochs:
        model.train()
        order=list(schedule(data['fit'],args.batch,seed*1009+epoch))
        fraction=epoch/max(1,args.epochs-1)
        tau=.012+.108*(1.-fraction)**2
        opt.param_groups[0]['lr']=args.lr*(.18+.82*math.cos(fraction*math.pi/2)**2)
        for rows in order[pos:]:
            opt.zero_grad(set_to_none=True)
            value=loss(model,rows,tau)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            pos+=1;count+=1
            if count%args.every==0 or count==args.until:
                save()
                if count==args.until:return False
        epoch+=1;pos=0
        report=assess(model,data['dev'],args.batch)
        score=report['ratio']
        if best is None or score>best:
            best=score
            store(out/'best.safetensors',model.state_dict(),dict(recipe,epoch=epoch))
        store(out/'final.safetensors',model.state_dict(),dict(recipe,epoch=epoch))
        track.append(dict(epoch=epoch,updates=count,dev=report,elapsed=elapsed(),temperature=tau))
        save()
        if epoch%2==0 or epoch in (1,args.epochs):
            print(mode,seed,epoch,count,round(score,6),report['wins'],list(map(round,elapsed())),flush=True)
    selected,weights=read(out/'best.safetensors')
    model.load_state_dict(weights)
    test='dev' if args.preview else 'mixed'
    results=dict(full=assess(model,data[test],args.batch),mask=assess(model,data[test],args.batch,True),
                 q8=assess(quantize_model(model),data[test],args.batch))
    total=elapsed()
    links=meta['stats']['fit']['links']*epoch
    write(out/'report.json',dict(meta=selected,data=meta,track=track,fold=test,scores=results,
        loading=load,cpu_wall=total,links=links,links_per_second=links/total[1],gpu_seconds=0,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('test',test,mode,seed,results['full'],flush=True)
    return True

def run(args):
    torch.set_num_threads(1)
    if min(args.batch,args.every,args.lr,args.epochs)<=0:raise ValueError('budget')
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.process_time();tick=time.monotonic()
    if shutil.disk_usage(args.out).free<1<<28:raise OSError('space')
    available=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
    if available<2<<30:raise MemoryError('capacity')
    data,meta=dataset(args)
    load=[time.process_time()-start,time.monotonic()-tick]
    print('corpus',meta['manifest'],meta['stats'],load,flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            folder=args.out/f'{mode}-{seed}'
            if (folder/'report.json').exists():
                previous=json.loads((folder/'report.json').read_text())
                if previous['data']!=meta or previous['meta']['code']!=sha(Path(__file__).read_bytes()):
                    raise ValueError('existing run differs')
                continue
            if not fit(args,data,meta,load,seed,mode,folder):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    for k,v in dict(width=24,batch=12,epochs=14,every=96,until=0,preview=0).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.004)
    p.add_argument('--seeds',nargs='+',type=int,default=[47,315,962])
    p.add_argument('--modes',nargs='+',default=['message','local','imitation','topology'])
    run(p.parse_args())
