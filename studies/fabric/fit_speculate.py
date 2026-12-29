"""Train a two-command compiler by supervised intervened cost prediction."""
from speculate import (Task,Relation,Counter,sha,raw,style,library,cpu,np,require,Path,
        json,argparse,random,time,resource,dataset,arguments,math,
        GATES,N,Conditional,pack,write,torch,nn,F,save,load,code as generator)


def code():return sha(Path(__file__).read_bytes()+generator().encode())


def comparison(q,y):
    diff=q[:,None]-q
    truth=y[:,None]-y
    valid=(truth>0)
    if not valid.any():return q.new_zeros(())
    weight=truth[valid].clamp(.08,1.)
    return (F.softplus(-diff[valid]/.36)*weight).sum()/weight.sum()


def loss(outputs,rows,a,rng):
    bill,circuit,timing=outputs
    total=bill.new_zeros(())
    start=0
    for ex in rows:
        k=len(ex.indices)
        end=start+k
        y=torch.from_numpy(ex.teacher).float()/3
        x=bill[start:end]
        scale=1.9
        q=-scale*(x-x.min())
        p=(-scale*y).softmax(0)
        rank=-(p*q.log_softmax(0)).sum()-torch.special.entr(p).sum()
        fit=F.smooth_l1_loss(x,y,beta=.6)
        item=rank*.65+fit
        if ex.mapped and a.method!='local':
            ids=[i for i,k in enumerate(ex.indices) if k in ex.mapped]
            real=[ex.mapped[int(ex.indices[i])] for i in ids]
            if a.scramble:rng.shuffle(real)
            # Use one shared unit for all observations of this function.
            log=torch.tensor([math.log(v[1]/ex.width)*6 for v in real])
            slack=torch.tensor([v[2] for v in real])
            pred=circuit[start:end][ids]
            delay=timing[start:end][ids]
            delta=(pred-pred.mean())-(log-log.mean())
            hardware=F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.3)
            arrival=F.smooth_l1_loss(delay,slack,beta=.25)
            item=item+a.weight*(hardware+.5*comparison(pred,log)+.3*arrival)
        total+=item
        start=end
    return total/len(rows)


def table(rows,z,name='q'):
    z[name+'.n']+=1
    truth=rows['truth']
    for tag,cost in rows.items():
        if tag=='truth':continue
        order=np.argsort(cost,kind='stable')
        rank=truth[order]
        diff=rank-truth.min()
        z[name+'.'+tag+'.hit']+=int(diff[0]==0)
        z[name+'.'+tag+'.one']+=float(diff[0])
        z[name+'.'+tag+'.four']+=float(diff[:4].min())
        z[name+'.'+tag+'.sixteen']+=float(diff[:16].min())


def stats(rows,output,z):
    start=0
    for ex in rows:
        end=start+len(ex.indices)
        bill,area,slack=[q[start:end].detach().numpy() for q in output]
        start=end
        n=ex.blind
        if n:
            lab=ex.teacher[:n].astype(np.float32)
            q=dict(truth=lab,bound=ex.costs[:n,0],net=bill[:n])
            table(q,z)
            z['q.missed']+=int(lab.min())-ex.best
            z['q.nprog']+=n
            z['q.raw']+=int(ex.costs[:n,0].min())
        ids=[i for i,k in enumerate(ex.indices) if k in ex.mapped]
        if len(ids)<2:continue
        t=[ex.mapped[int(ex.indices[i])] for i in ids]
        true=np.array([x[1] for x in t])
        norm=true/true.min()*100
        table(dict(truth=norm,bound=ex.costs[ids,0],net=area[ids],price=ex.teacher[ids],
                   local=bill[ids]),z,'m')
        z['m.timing']+=float(np.mean(np.abs(np.array([x[2] for x in t])-slack[ids])))
        z['m.nprog']+=len(t)


def display(rec):
    z=Counter(rec['stats'])
    return [round(rec['loss'],4)]+[
         round(z[k]/max(1,z[k[0]+'.n']),4) for k in (
             'q.missed','q.net.one','q.net.four','q.net.sixteen','q.bound.one',
             'm.net.one','m.local.one','m.price.one','m.bound.one','m.timing')]


def epoch(net,opt,items,a,i):
    t=cpu()
    training=opt is not None
    net.train(training)
    seq=items.copy()
    rng=random.Random(a.seed+397*i)
    if training:rng.shuffle(seq)
    size=a.batch if training else 2
    results=Counter()
    value=0.
    with torch.set_grad_enabled(training):
        for j in range(0,len(seq),size):
            rows=seq[j:j+size]
            out=net(*pack(rows))
            objective=loss(out,rows,a,rng)
            require(bool(torch.isfinite(objective)),'nonfinite')
            value+=objective.item()*len(rows)
            if training:
                opt.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.2,error_if_nonfinite=True)
                opt.step()
            else:stats(rows,out,results)
    return dict(stats=dict(results),loss=value/len(items),cpu=cpu()-t)


def train(a):
    start=cpu()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    tr,dev,sig,budget=dataset(a)
    net=Conditional(a.width,a.method)
    cfg=dict(engine=code(),data=sig,sets=[list(v[:3]) for v in a.datasets],
          params=sum(v.numel() for v in net.parameters()),counts=budget,fit=len(tr),dev=len(dev),
          **{k:v for k,v in vars(a).items() if k not in ('out','datasets','sources','stop')})
    print(sha(raw(cfg)),len(tr),len(dev),budget,cfg['params'],round(cpu()-start,3),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    a.out.mkdir(exist_ok=True,parents=True)
    f=a.out/'resume.pt'
    if f.exists():
        q=torch.load(f,map_location='cpu',weights_only=True)
        require(q['config']==cfg,'resume inputs changed')
        net.load_state_dict(q['model'])
        opt.load_state_dict(q['optimizer'])
        history=q['history']
        torch.set_rng_state(q['rng'])
    else:
        history=[]
        save(net,a.out/'initial.safetensors',cfg)
    for i in range(len(history),a.epochs):
        opt.param_groups[0]['lr']=a.lr*(.6+.4*math.cos(math.pi*i/a.epochs))
        train_result=epoch(net,opt,tr,a,i)
        result=epoch(net,None,dev,a,i)
        print(i,round(train_result['loss'],4),display(result),round(train_result['cpu'],3),flush=True)
        history.append(dict(fit=train_result,valid=result))
        tmp=f.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(),config=cfg,history=history,optimizer=opt.state_dict(),
                        rng=torch.get_rng_state()),tmp)
        tmp.replace(f)
        if i+1==a.stop:return
    reports={}
    for tag in ('initial','last','int8'):
        w=a.out/(tag+'.safetensors')
        if tag!='initial':save(net,w,cfg,tag=='int8')
        candidate,info=load(w)
        require(info['meta']==cfg,'record')
        x=epoch(candidate,None,dev,a,a.epochs)
        reports[tag]=dict(sha=sha(w.read_bytes()),validation=x)
        print(tag,display(x),flush=True)
    write(a.out/'metrics.json',dict(config=cfg,epochs=history,checks=reports,last_cpu=cpu()-start,
          wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--method',default='full')
    p.add_argument('--scramble',action='store_true')
    for k,v in dict(width=48,epochs=32,seed=598,batch=5,lr=.004,weight=1.,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(arguments(p))
