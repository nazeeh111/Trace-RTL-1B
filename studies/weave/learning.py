"""Train the gate writer from observed branches of a search tree."""
from lessons import (dataset,pack,Task,restore,Analyzer,STOP,WIDTH,COUNT,
          require,np,torch,sha,raw,cpu,time,random,Counter,Path,math,
          code as data_version)
from author import Composer,F,nn,save,recover,write,resource,argparse,code as network


def code():return sha(Path(__file__).read_bytes()+(data_version()+network()).encode())


def masked_log(v,alive):
    return v.masked_fill(~alive,-10000.).log_softmax(dim=1)


def forward(model,records,method):
    obs,ids,mask,target,w,labels=pack(records)
    logits,now,later=model(*obs)
    rows=torch.arange(len(w))
    direct=ids[rows,labels]
    primary=F.cross_entropy(logits,direct,reduction='none')
    if method=='imitate':return (primary*w).sum()/w.sum(),(logits,now,later,ids,mask,target,direct)
    known=target[:,:,1]
    # Unknown siblings do not enter this normalization. Teach the
    # network a distribution over observed *consequences* of one edit.
    goals=masked_log(known/.35,mask)
    proposed=masked_log(logits.gather(1,ids),mask)
    divergence=(goals.exp()*(goals-proposed)).sum(1)
    pred=torch.stack([t.gather(1,ids)-t[:,STOP:] for t in (now,later)],2)
    residual=F.smooth_l1_loss(pred,target,reduction='none',beta=.7)
    effect=(residual*mask.unsqueeze(2)).sum((1,2))/(mask.sum(1)*2)
    # Distil a full-vocabulary policy as well. Give a nontrivial edit
    # more mass than a stop when the latter is the modal observation.
    wins=direct!=STOP
    scale=torch.where(wins,w,0.45*w)
    contrast=primary*scale+.45*w*divergence+.55*w*effect
    return contrast.sum()/w.sum(),(logits,now,later,ids,mask,target,direct)


def diagnose(group,q,bins):
    logits,now,later,ids,mask,target,desired=q
    row=torch.arange(len(group))
    pred=logits.argmax(1)
    local=logits.gather(1,ids).masked_fill(~mask,-10000.).argmax(1)
    outcome=target[row,local,1]
    best=target[:,:,1].masked_fill(~mask,-10000.).max(1).values
    ticket=desired!=STOP
    generated=(ids==pred[:,None])&mask
    known=generated.any(1)
    match=(pred==desired)
    for name,keep in [('all',torch.ones_like(match)),('start',torch.tensor([z.depth==0 and not z.measured for z in group])),
                      ('mapped',torch.tensor([z.measured for z in group]))]:
        if not keep.any():continue
        def total(v):return int((v&keep).sum())
        bins[name].update(n=int(keep.sum()),exact=total(match),action=total(ticket),
                  edited=total(pred!=STOP),right=total(ticket&match),observed=total(known),
                  local=total(best==outcome),regret=float((best-outcome)[keep].sum()),
                  benefit=float(outcome[keep].sum()),oracle=float(best[keep].sum()))


def epoch(net,optim,data,a,round_):
    t=cpu()
    net.train(optim is not None)
    order=list(data)
    bins={k:Counter() for k in ('all','start','mapped')}
    if optim:random.Random(str(a.seed)+'/'+str(round_)).shuffle(order)
    loss_=0.
    with torch.set_grad_enabled(optim is not None):
        for i in range(0,len(order),a.batch):
            z=order[i:i+a.batch]
            if optim:optim.zero_grad(set_to_none=True)
            loss,out=forward(net,z,a.method if optim else 'joint')
            require(torch.isfinite(loss).item(),'divergent')
            loss_+=loss.item()*len(z)
            if optim:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                optim.step()
            else:diagnose(z,out,bins)
    return dict(cost=loss_/len(order),cpu=cpu()-t,details={k:dict(v) for k,v in bins.items()})


def numbers(x):
    r=[round(x['cost'],4)]
    for key in ('start','mapped'):
        b=Counter(x['details'][key])
        if b['n']:
            r.append([b['n'],b['exact'],b['action'],b['right'],b['observed'],
                    b['edited'],round(b['regret']/b['n'],4)])
    return r


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t=cpu()
    start=time.monotonic()
    a.out.mkdir(exist_ok=True,parents=True)
    rows,hold,signature,stats=dataset(a)
    info=dict(source=code(),data=signature,**{k:v for k,v in vars(a).items()
            if k not in ('book','traces','feedback','out','stop')})
    net=Composer(a.width,a.layers,a.rank,a.kind)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01)
    traces=[]
    checkpoint=a.out/'resume.pt'
    if checkpoint.exists():
        rec=torch.load(checkpoint,weights_only=True,map_location='cpu')
        require(rec['meta']==info,'wrong checkpoint')
        net.load_state_dict(rec['weights'])
        optimizer.load_state_dict(rec['optimizer'])
        torch.random.set_rng_state(rec['rng'])
        traces=rec['traces']
        require((a.out/'initial.safetensors').is_file(),'missing start')
    else:save(net,a.out/'initial.safetensors',info)
    stats.update(validation=len(hold),params=sum(v.numel() for v in net.parameters()))
    print('start',a.kind,a.method,len(traces),stats,signature,round(cpu()-t,4),flush=True)
    for j in range(len(traces),a.epochs):
        rate=a.lr*(.06+.94*math.cos(.5*j*math.pi/a.epochs)**2)
        for group in optimizer.param_groups:group['lr']=rate
        tr=epoch(net,optimizer,rows,a,j)
        dev=epoch(net,None,hold,a,j)
        traces.append(dict(epoch=j,lr=rate,training=tr,validation=dev))
        print(j,round(tr['cost'],4),numbers(dev),round(tr['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=checkpoint.with_suffix('.partial')
        torch.save(dict(weights=net.state_dict(),optimizer=optimizer.state_dict(),meta=info,
                     traces=traces,rng=torch.random.get_rng_state()),tmp)
        tmp.replace(checkpoint)
        if j+1==a.stop:return
    for key in ('last','int8'):save(net,a.out/(key+'.safetensors'),info,key=='int8')
    check={}
    for key in ('initial','last','int8'):
        f=a.out/(key+'.safetensors')
        neural,head=recover(f)
        require(head['meta']==info,'mismatched output')
        q=epoch(neural,None,hold,a,a.epochs)
        print(key,numbers(q),flush=True)
        check[key]=dict(hash=sha(f.read_bytes()),score=q)
    write(a.out/'metrics.json',dict(info=info,history=traces,stats=stats,validation=check,
            cpu=cpu()-t,wall=time.monotonic()-start,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('book','traces','out'):p.add_argument(v,type=Path)
    p.add_argument('--feedback',type=Path)
    p.add_argument('--method',choices=('joint','imitate','shuffled','immediate','no-feedback'),default='joint')
    p.add_argument('--kind',choices=('joint','marginals','fixed'),default='joint')
    for k,v in dict(seed=1823,width=80,layers=2,rank=48,end=384,observed=0,
                    batch=128,lr=.002,epochs=24,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
