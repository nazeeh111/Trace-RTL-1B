"""Multi-instrument training of a pre-synthesis differentiable circuit model."""
from timing_net import (sha,raw,Path,code as network,load,save,HEADS,torch,Circuit,F,Counter,np,
                  require,cpu,time,fold,build,batch,argparse,json,resource,random,math)
from copy import deepcopy


def code():return sha(Path(__file__).read_bytes()+network().encode())


def targets(y,ids,loss,rng):
    if loss=='proxy':
        y=y.clone()
        y[:,1:]=-1
    if loss=='shuffle':
        y=y.clone()
        offset=0
        for n in ids:
            idx=torch.arange(offset,offset+n)
            # Keep the same missing observations, scramble within a
            # parent and instrument. Never move an observation across splits.
            for j in range(len(HEADS)):
                live=idx[y[idx,j,0]>0]
                y[live,j]=y[live[torch.randperm(len(live),generator=rng)],j]
            offset+=n
    return y


def objective(pred,answer,sizes,loss):
    ok=answer[:,:,0]>0
    if not bool(ok.any()):return
    residual=torch.log(pred.clamp_min(.0001)/answer.clamp_min(.0001))
    # One term for absolute calibration, a second for counterfactual
    # changes on equal input functions, irrespective of difficulty.
    weight=pred.new_tensor([16.,6.])
    absolute=F.smooth_l1_loss(residual[ok]*weight,torch.zeros_like(residual[ok]))
    if loss=='absolute':return absolute
    groups=torch.repeat_interleave(torch.arange(len(sizes)),torch.tensor(sizes))
    parents=groups[:,None]==groups
    left,right=torch.where(torch.triu(parents,1))
    shared=ok[left]&ok[right]
    if not bool(shared.any()):return absolute
    diffs=(residual[left]-residual[right])[shared]*weight
    return absolute+1.5*F.smooth_l1_loss(diffs,torch.zeros_like(diffs))


def groups(table,keys,count):
    for i in range(0,len(keys),count):
        yield [table[p] for p in keys[i:i+count]]


def report(truth,estimate,test):
    stats=Counter()
    for y,z in zip(truth,estimate,strict=True):
        ok=y[:,0]>0
        if not ok.any():continue
        y,z=y[ok],z[ok]
        n=len(y)
        err=np.abs(y-z)
        stats.update(circuits=n,area=float((err[:,0]/y[:,0]).sum()),delay=float(err[:,1].sum()),
             timing=int(((z[:,1]<=2)==(y[:,1]<=2)).sum()))
        if n<=1 or not np.any(y[:,1]<=2):continue
        # Compare all alternatives on the *same* parent. Charge one
        # refusal separately, so predicting late everywhere cannot win.
        valid=y[:,1]<=2
        opt=y[valid,0].min()
        permitted=z[:,1]<=2
        j=(np.where(permitted,z[:,0],np.inf).argmin() if permitted.any() else z[:,1].argmin())
        stats.update(parents=1,none=int(not permitted.any()),late=int(not valid[j]),
                     regret=max(0.,float(y[j,0]/opt-1)) if valid[j] else 0.,
                     best=int(valid[j] and y[j,0]==opt))
        # Rank accuracy on all unequal area pairs, independent of slack.
        a,b=np.triu_indices(n,1)
        d=np.sign(y[a,0]-y[b,0])
        p=np.sign(z[a,0]-z[b,0])
        stats.update(pairs=int((d!=0).sum()),right=float(((d!=0)*(.5+.5*d*p)).sum()))
    n=max(1,stats['circuits'])
    m=max(1,stats['parents'])
    return dict(circuits=stats['circuits'],parents=stats['parents'],
            area=100*stats['area']/n,delay=stats['delay']/n,timing=stats['timing']/n,
            order=stats['right']/max(1,stats['pairs']),refuse=stats['none'],late=stats['late'],
            excess=100*stats['regret']/max(1,m-stats['late']),best=stats['best'])


@torch.no_grad()
def evaluate(model,table,dev,a,tag,verbose=True):
    model.eval()
    labels=[]
    outputs=[]
    for bunch in groups(table,dev,a.batch):
        v,y=batch(bunch)
        guess=model(v)
        require(torch.isfinite(guess).all(),'nonfinite predictions')
        sizes=[len(g) for g in bunch]
        labels.extend(y.split(sizes))
        outputs.extend(guess.split(sizes))
    result={}
    for i,name in enumerate(HEADS):
        if a.loss=='proxy':target=0
        else:target=i
        result[name]=r=report([y[:,i].numpy() for y in labels],[y[:,target].numpy() for y in outputs],name)
        if r['circuits'] and verbose:
            print(tag,name,[round(v,5) for v in r.values()],flush=True)
    return result


def value(q):
    # Criteria fixed before any external estimates. Select a model on
    # pre-layout RTL and placed instruments, leaving routed labels unseen.
    useful=[q[t] for t in ('rtl','placed') if q[t]['parents']]
    require(useful,'no validation labels')
    return sum(y['area']*.01+.4*y['delay']+.5*(1-y['order']) for y in useful)/len(useful)


def transaction(t,path):
    temp=path.with_suffix('.partial')
    torch.save(t,temp)
    temp.replace(path)


def learn(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    start=time.monotonic()
    a.out.mkdir(parents=True,exist_ok=True)
    table,signature,stats=build(a.data,a.limit,a.tags)
    keys=sorted(k for k in table if fold(k)=='fit')
    dev=sorted(set(table)-set(keys))
    require(keys and dev,'empty partition')
    torch.manual_seed(a.seed)
    net=Circuit(a.width,a.mode,a.tau)
    cfg=dict(engine=code(),dataset=signature,config={k:v for k,v in vars(a).items() if k not in
         ('data','out','until')},fit=len(keys),dev=len(dev),statistics=stats,
         parameters=sum(w.numel() for w in net.parameters()))
    print('loaded',sha(raw(cfg)),cfg['parameters'],len(keys),len(dev),stats,round(cpu()-t,4),flush=True)
    path=a.out/'local.pt'
    optimizer=torch.optim.AdamW(net.parameters(),a.lr,weight_decay=.008)
    history=[]
    best=None
    if path.exists():
        memo=torch.load(path,map_location='cpu',weights_only=True)
        require(memo['settings']==cfg,'recovery would change the trial')
        net.load_state_dict(memo['state'])
        optimizer.load_state_dict(memo['opt'])
        history=memo['series']
        best=memo['best']
        print('resumed',len(history),flush=True)
    else:
        save(a.out/'initial.safetensors',net,cfg)
        evaluate(net,table,dev,a,'cold')
    for epoch in range(len(history),min(a.epochs,a.until or a.epochs)):
        tick=cpu()
        lr=a.lr*(.12+.88*math.cos(epoch*math.pi*.5/a.epochs)**2)
        for x in optimizer.param_groups:x['lr']=lr
        visits=keys.copy()
        random.Random(a.seed+epoch).shuffle(visits)
        rng=torch.Generator().manual_seed(a.seed+epoch)
        net.train()
        losses=[]
        for i,bunch in enumerate(groups(table,visits,a.batch)):
            v,y=batch(bunch)
            m=[len(g) for g in bunch]
            z=targets(y,m,a.loss,rng)
            loss=objective(net(v),z,m,a.loss)
            if loss is None:continue
            require(torch.isfinite(loss),'nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if epoch==0 and i in (0,10):print('step',i,losses[-1],round(cpu()-tick,4),flush=True)
        train=cpu()-tick
        q=evaluate(net,table,dev,a,str(epoch),False)
        metric=value(q)
        if not best or metric<best[0]:best=(metric,epoch,deepcopy(net.state_dict()))
        record=dict(epoch=epoch,loss=sum(losses)/len(losses),val=q,score=metric,train=train,dev=cpu()-tick-train,
                    peak=resource.getrusage(0).ru_maxrss)
        history.append(record)
        transaction(dict(settings=cfg,state=net.state_dict(),best=best,opt=optimizer.state_dict(),series=history),path)
        print('epoch',epoch,round(record['loss'],5),round(metric,5),
                [round(q[s]['order'],4) for s in HEADS],[round(q[s]['delay'],4) for s in HEADS],
                round(cpu()-tick,3),record['peak'],flush=True)
    if len(history)<a.epochs:return
    out={}
    for label,epoch in [('last',a.epochs-1),('best',best[1]),('int8',best[1])]:
        if label=='best':net.load_state_dict(best[2])
        f=a.out/(label+'.safetensors')
        h=save(f,net,dict(cfg,epoch=epoch),label=='int8')
        loaded,meta=load(f)
        metrics=evaluate(loaded,table,dev,a,label)
        out[label]=dict(digest=h,epoch=epoch,measures=metrics)
    record=dict(settings=cfg,series=history,exports=out)
    (a.out/'report.json').write_bytes(raw(record)+b'\n')
    print('done',best[1],round(cpu()-t,4),round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--tags',nargs='+',default=['lab','place','arith','readout'])
    for k,v in dict(width=32,batch=5,mode='path',tau=.012,loss='pair',epochs=28,lr=.0035,
                 seed=6089,limit=4096,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    learn(p.parse_args())
