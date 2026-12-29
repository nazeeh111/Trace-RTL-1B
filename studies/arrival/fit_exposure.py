"""Counterfactual training of a set predictor and uncertainty head."""
from exposure import (dataset,Path,Exposure,torch,export,restore,code as policy,
      batch,HEAD,np,Counter,sha,raw,cpu,require,resource,math,monotonic,fold,
      F,json,argparse,defaultdict)
from fit_delay import objective,groups,transaction,report
from copy import deepcopy
import random


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def loss(net,rows,labels,paths,sizes,mode,rng):
    if mode=='shuffle':
        ids=[]
        start=0
        for n in sizes:
            ids.extend(start+k for k in rng.sample(range(n),n))
            start+=n
        labels=labels[ids]
        paths=paths[ids]
    y,spread,aux,attention=net(*rows)
    ok=labels[:,:,0]>0
    base=objective(y,labels,sizes,'absolute' if mode=='absolute' else 'pair')
    # Laplace residual likelihood. A path target describes the actual
    # delay attributable to heavily loaded gates (and the peak driver).
    residual=(y[:,:,1]-labels[:,:,1]).abs()
    uncertainty=((residual/spread)+spread.log())[ok].mean()
    fit=paths[:,0]>=0
    if fit.any() and mode!='unlabeled':
        v=aux[fit]
        w=paths[fit]
        path=F.smooth_l1_loss(v*3.,w*3.)
    else:path=base*0
    return base+.18*uncertainty+.25*path


@torch.no_grad()
def evaluate(net,table,dev,log=False):
    net.eval()
    true=defaultdict(list)
    output=defaultdict(list)
    old=defaultdict(list)
    stats=Counter()
    for i in range(0,len(dev),8):
        keys=dev[i:i+8]
        blocks=[table[p] for p in keys]
        rows,y,path,sizes=batch(blocks)
        z,s,h,weights=net(*rows)
        b=rows[2]
        require(torch.isfinite(z).all() and torch.isfinite(s).all(),'nonfinite prediction')
        offset=0
        for (_,channel),n in zip(keys,sizes,strict=True):
            sl=slice(offset,offset+n)
            for j,name in enumerate(HEAD):
                target=y[sl,j]
                ok=target[:,0]>0
                if not ok.any():continue
                for k in (name,channel+'_'+name):
                    true[k].append(target.numpy())
                    output[k].append(z[sl,j].numpy())
                    old[k].append(b[sl,j].numpy())
                hit=(target[:,1]-z[sl,j,1]).abs()
                stats[name+'_observed']+=int(ok.sum())
                stats[name+'_within']+=int(((hit<=s[sl,j])&ok).sum())
                stats[name+'_uncertainty']+=float(s[sl,j][ok].sum())
            offset+=n
        active=path[:,0]>=0
        if active.any():
            stats['labeled']+=int(active.sum())
            stats['load_error']+=float((h[active,0]-path[active,0]).abs().sum())
            stats['peak_error']+=float((h[active,1]-path[active,1]).abs().sum())
    result={}
    for key in sorted(true):
        result[key]=r=report(true[key],output[key],key)
        r['original']=report(true[key],old[key],key)
        if log:print(key,*[round(r[k],5) for k in ('circuits','parents','area','delay','timing',
                        'order','late','excess','best')],flush=True)
    result['uncertainty']=dict(stats)
    return result


def metric(v):
    # Avoid selecting an epoch from the handful of port-level annotations.
    q=[v[k] for k in HEAD if k in v]
    return float(np.mean([.01*y['area']+.4*y['delay']+.5*(1-y['order']) for y in q]))


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t=cpu()
    start=monotonic()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg,table=dataset(a.cache,a.data,a.limit)
    fit=sorted(k for k in table if fold(k[0])=='fit')
    dev=sorted(set(table)-set(fit))
    require(fit and dev and not ({k[0] for k in fit}&{k[0] for k in dev}),'partition')
    (x,z,_),_,_,_=batch([table[p] for p in fit])
    model=Exposure(x.shape[-1],z.shape[-1],a.width,a.mode)
    model.normalize(x,z)
    del x,z
    opts={k:v for k,v in vars(a).items() if k not in ('cache','data','out','until')}
    settings=dict(engine=code(),config=opts,labels=cfg,fit=len(fit),dev=len(dev),
          parameters=sum(p.numel() for p in model.parameters()))
    print('setup',sha(raw(settings)),cfg['counts'],settings['parameters'],len(fit),len(dev),
          round(cpu()-t,4),flush=True)
    where=a.out/'local.pt'
    history=[]
    best=None
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.008)
    if where.exists():
        r=torch.load(where,map_location='cpu',weights_only=True)
        require(settings==r['settings'],'recovery')
        history,best=r['history'],r['best']
        model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer'])
        print('resumed',len(history),flush=True)
    else:export(a.out/'initial.safetensors',model,settings)
    for e in range(len(history),min(a.epochs,a.until or a.epochs)):
        tick=cpu()
        lr=a.lr*(.6+.4*math.cos(math.pi*e/a.epochs))
        for q in opt.param_groups:q['lr']=lr
        rng=random.Random(a.seed+e)
        order=fit.copy()
        rng.shuffle(order)
        model.train()
        losses=[]
        for block in groups(table,order,a.batch):
            u=loss(model,*batch(block),a.loss,rng)
            require(torch.isfinite(u),'invalid objective')
            opt.zero_grad(set_to_none=True)
            u.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(u.detach()))
        spent=cpu()-tick
        q=evaluate(model,table,dev)
        rank=metric(q)
        record=dict(epoch=e,objective=sum(losses)/len(losses),metric=rank,dev=q,train_cpu=spent,
                    valid_cpu=cpu()-tick-spent,peak=resource.getrusage(0).ru_maxrss)
        if best is None or rank<best[0]:best=rank,e,deepcopy(model.state_dict())
        history.append(record)
        transaction(dict(settings=settings,model=model.state_dict(),optimizer=opt.state_dict(),
                    history=history,best=best),where)
        print('epoch',e,round(rank,6),
          [[k,round(q[k]['order'],4),round(q[k]['delay'],4),q[k]['late']] for k in
             ('proxy','rtl','placed','motion_proxy','motion_rtl') if k in q],
          round(cpu()-tick,4),record['peak'],flush=True)
    if len(history)<a.epochs:return
    ends={}
    for tag,e in [('last',len(history)-1),('best',best[1]),('int8',best[1])]:
        if tag=='best':model.load_state_dict(best[2])
        path=a.out/(tag+'.safetensors')
        h=export(path,model,dict(settings,epoch=e),tag=='int8')
        net,m=restore(path)
        q=evaluate(net,table,dev,tag=='int8')
        ends[tag]=dict(sha=h,epoch=e,metrics=q)
    summary=dict(settings=settings,history=history,exports=ends)
    (a.out/'metrics.json').write_bytes(raw(summary)+b'\n')
    print('done',best[1],round(cpu()-t,4),round(monotonic()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','out'):p.add_argument(k,type=Path)
    p.add_argument('--data',required=True,type=Path,nargs='+')
    p.add_argument('--loss',choices=['full','absolute','shuffle','unlabeled'],default='full')
    for k,v in dict(mode='driver',epochs=28,width=48,seed=63381,batch=12,limit=100000,until=0,lr=.004).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
