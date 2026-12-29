"""Counterfactual training with exact conditioning and parent-disjoint validation."""
from process_model import (Path,sha,raw,torch,nn,F,export,restore,np,assemble,require,code as policy,
       Example,pack,Process,SCALES,criterion,dataclass,HEAD,Counter,json,cpu,resource,
       monotonic,math,fold,argparse,random)
from fit_delay import transaction,groups
from copy import deepcopy


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def shuffle(labels,rng):
    # Permute paired area/delay observations only among available rows.
    y=labels.clone()
    for i in range(len(y)):
        for j in range(0,6,2):
            ix=torch.where(y[i,:,j]>0)[0].tolist()
            y[i,ix,j:j+2]=labels[i,rng.sample(ix,len(ix)),j:j+2]
    return y


def summary(net,table,dev,details=False):
    net.eval()
    z=Counter()
    groups_=Counter()
    with torch.no_grad():
        for q in groups(table,dev,12):
            params,y=pack(q)
            a,c=net(*params)
            val=criterion(a,c,y,'full')
            z['mass']+=len(q)
            z['score']+=float(val)*len(q)
            if not details:continue
            for j,name in enumerate(HEAD):
                obs=y[:,:,2*j:2*j+2]
                ok=obs[:,:,0]>0
                if not ok.any():continue
                stats=groups_.setdefault(name,Counter())
                prior=a[:,2*j:2*j+2].transpose(1,2)
                scale=prior.new_tensor(SCALES)
                e=obs.clamp_min(.0001).log()/scale
                residual=e-prior
                v=c[:,2*j:2*j+2]
                slope=v/v.diagonal(dim1=2,dim2=3).unsqueeze(-1)
                slope=slope.permute(0,2,3,1)
                # Every legal probe and every different target, exactly once.
                estimate=prior[:,None]+slope*residual[:,:,None]
                direct=prior[:,None].expand_as(estimate)
                n=y.shape[1]
                live=ok[:,None]&ok[:,:,None]&~torch.eye(n,dtype=torch.bool)
                reference=obs[:,None].expand_as(direct)
                stats.update(rows=int(ok.sum()),pairs=int(live.sum()))
                for key,w in [('before',direct),('after',estimate)]:
                    err=(torch.exp(w*scale)-reference).abs()[live]
                    act=reference[live]
                    stats[key+'_area']+=float((err[:,0]/act[:,0]).sum())
                    stats[key+'_delay']+=float(err[:,1].sum())
                    meet=w[:,:,:,1] <= math.log(2.)/SCALES[1]
                    stats[key+'_timing']+=int((meet[live]==(act[:,1]<=2.)).sum())
    terms={}
    for k,s in groups_.items():
        terms[k]={q:v if q in ('rows','pairs') else v/max(1,s['pairs']) for q,v in s.items()}
    return z['score']/z['mass'],terms


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    now=monotonic()
    a.out.mkdir(exist_ok=True,parents=True)
    cfg,table=assemble(a.cache,a.data)
    fit=sorted(k for k in table if fold(k[0])=='fit')
    dev=sorted(k for k in table if fold(k[0])=='dev')
    require(fit and dev and not {k[0] for k in fit}&{k[0] for k in dev},'split')
    torch.manual_seed(a.seed)
    x,z,b=table[fit[0]].vectors
    model=Process(x.size(2),z.size(1),a.width,a.mode)
    model.calibrate([table[k] for k in fit])
    settings=dict(source=cfg,code=code(),mode=a.mode,width=a.width,lr=a.lr,epochs=a.epochs,
           loss=a.loss,seed=a.seed,batch=a.batch,fit=len(fit),dev=len(dev),
           parameters=sum(p.numel() for p in model.parameters()))
    print('setup',sha(raw(settings)),a.mode,a.loss,len(fit),len(dev),settings['parameters'],
          round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)
    where=a.out/'state.pt'
    best=None
    history=[]
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.015)
    if where.exists():
        r=torch.load(where,map_location='cpu',weights_only=True)
        require(raw(settings)==raw(r['settings']),'different run')
        model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer'])
        history,best=r['history'],r['best']
        print('resumed',len(history),flush=True)
    else:export(a.out/'initial.safetensors',model,settings)
    for e in range(len(history),min(a.epochs,a.until or a.epochs)):
        tick=cpu()
        lr=a.lr*(.56+.44*math.cos(math.pi*e/a.epochs))
        for row in opt.param_groups:row['lr']=lr
        rng=random.Random(a.seed+e)
        order=fit.copy()
        rng.shuffle(order)
        model.train()
        losses=[]
        for group in groups(table,order,a.batch):
            data,labels=pack(group)
            if a.loss=='shuffle':labels=shuffle(labels,rng)
            val=criterion(*model(*data),labels,a.loss)
            require(torch.isfinite(val),'invalid loss')
            opt.zero_grad(set_to_none=True)
            val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(val.detach()))
        spent=cpu()-tick
        price,_=summary(model,table,dev)
        require(math.isfinite(price),'invalid validation')
        rec=dict(epoch=e,objective=float(np.mean(losses)),score=price,train_cpu=spent,
                 valid_cpu=cpu()-tick-spent,peak=resource.getrusage(0).ru_maxrss)
        if best is None or price<best[0]:best=price,e,deepcopy(model.state_dict())
        history.append(rec)
        transaction(dict(settings=settings,model=model.state_dict(),optimizer=opt.state_dict(),
                    history=history,best=best),where)
        print(e,round(rec['objective'],5),round(price,5),best[1],round(cpu()-tick,4),rec['peak'],flush=True)
    if len(history)<a.epochs:return
    ends={}
    for tag,e in [('last',len(history)-1),('best',best[1]),('int8',best[1])]:
        if tag=='best':model.load_state_dict(best[2])
        path=a.out/(tag+'.safetensors')
        h=export(path,model,dict(settings,epoch=e),tag=='int8')
        net,m=restore(path)
        metric,s=summary(net,table,dev,True)
        if tag=='int8':
            for k,v in s.items():
                print(k,v['rows'],v['pairs'],*[round(v[w+'_'+name],5) for name in
                       ['area','delay','timing'] for w in ('before','after')],flush=True)
        ends[tag]=dict(sha=h,epoch=e,metrics=s,loss=metric)
    report=dict(settings=settings,history=history,exports=ends)
    (a.out/'metrics.json').write_bytes(raw(report)+b'\n')
    print('done',best[1],round(cpu()-t,4),round(monotonic()-now,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--data',nargs='+',type=Path,required=True)
    p.add_argument('--loss',choices=('full','marginal','joint','shuffle'),default='full')
    for k,v in dict(mode='complete',epochs=36,width=48,seed=63893,batch=12,until=0,lr=.003).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
