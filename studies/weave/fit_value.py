"""Losses for local and deferred costs, calibration, export and recovery."""
from outlook import (Power,torch,F,nn,require,cpu,time,Counter,random,json,Path,sha,
        resource,examples,write,math,argparse,save,recover,code as observer)


def code():return sha(Path(__file__).read_bytes()+observer().encode())


def pack(rows):
    n=len(rows)
    m=max(len(x.inputs) for x in rows)
    features=torch.zeros(n,m,475)
    labels=torch.zeros(n,m,4)
    seen=torch.zeros(n,m,dtype=torch.bool)
    measured=torch.zeros_like(seen)
    for j,x in enumerate(rows):
        k=len(x.inputs)
        features[j,:k]=x.inputs
        labels[j,:k]=x.labels
        seen[j,:k]=True
        measured[j,:k]=x.mask
    return features,labels,seen,measured


def center(y,mask):
    mean=(y*mask[:,:,None]).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)[:,:,None]
    return y-mean


def divergence(v,y,mask):
    def prob(u):return (-u/.65).masked_fill(~mask[:,:,None],-10000.).log_softmax(1)
    p=prob(y)
    return (p.exp()*(p-prob(v))).sum(1)


def compare(pred,truth,mask):
    n=mask.sum(1,keepdim=True).clamp_min(1)
    p=center(pred,mask)
    y=center(truth.clamp_min(.001).log()*16.,mask)
    cost=F.smooth_l1_loss(p,y,beta=.75,reduction='none')
    return (cost*mask[:,:,None]).sum(1)/n+.38*divergence(p,y,mask)


def loss(net,group,method):
    x,y,v,s=pack(group)
    q=net(x.flatten(0,1)).view(*v.shape,4)
    u=compare(q[:,:,:2],y[:,:,:2],v)
    objective=u[:,0].mean()
    if method=='immediate':objective=objective+.65*compare(q[:,:,1:2],y[:,:,:1],v).mean()
    else:objective=objective+.65*u[:,1].mean()
    if method not in ('no-feedback','proxy','immediate') and s.any():
        z=compare(q[:,:,2:],y[:,:,2:],s)
        j=s.sum(1)>=2
        if j.any():objective=objective+.72*(z[j,0]+.24*z[j,1]).mean()
    return objective,(q.detach(),y,v,s,x[:,:,11])


def diagnostics(batch,bins):
    q,y,mask,measured,price=batch
    for name,k,valid in [('proxy',0,mask),('future',1,mask),('mapped',2,measured),('delay',3,measured)]:
        eligible=valid.sum(1)>=2
        if not eligible.any():continue
        def choose(v):return v.masked_fill(~valid,1.e7).argmin(1)
        p=choose(q[:,:,k])
        static=choose(price)
        best=choose(y[:,:,k])
        keep=choose(q[:,:,0])
        ids=torch.arange(len(eligible))[eligible]
        a=y[:,:,k]
        def regret(r):return float((100.*(a[ids,r[ids]]/a[ids,best[ids]]-1.)).sum())
        bins[name].update(n=len(ids),regret=regret(p),static=regret(static),
                         direct=regret(keep),hit=int((a[ids,p[ids]]==a[ids,best[ids]]).sum()),
                         active=int((p[ids]!=static[ids]).sum()))


def epoch(model,opt,rows,a,j):
    t=cpu()
    order=list(rows)
    if opt:random.Random(997*a.seed+j).shuffle(order)
    sums={k:Counter() for k in ('proxy','future','mapped','delay')}
    objective=0.
    model.train(opt is not None)
    with torch.set_grad_enabled(opt is not None):
        for i in range(0,len(order),a.batch):
            group=order[i:i+a.batch]
            if opt:opt.zero_grad(set_to_none=True)
            score,extra=loss(model,group,a.method)
            require(torch.isfinite(score).item(),'nonfinite loss')
            if opt:
                score.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
            else:diagnostics(extra,sums)
            objective+=score.item()*len(group)
    return dict(loss=objective/len(order),cpu=cpu()-t,stats={k:dict(v) for k,v in sums.items()})


def result(q):
    return [round(q['loss'],3)]+[[v['n'],v['hit'],round(v['regret']/v['n'],3),
          round(v['static']/v['n'],3),round(v['direct']/v['n'],3)]
          for k,v in q['stats'].items() if v]


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    wall=time.monotonic()
    rows,hold,digest,stats=examples(a)
    info=dict(engine=code(),inputs=digest,**{k:v for k,v in vars(a).items() if k not in
                    ('book','traces','feedback','signals','out','stop')})
    model=Power(a.width,a.repeats,a.kind)
    stats.update(parameters=sum(w.numel() for w in model.parameters()),validation=len(hold))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.017)
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/'resume.pt'
    record=[]
    if path.exists():
        q=torch.load(path,map_location='cpu',weights_only=True)
        require(q['stamp']==info,'run changed')
        model.load_state_dict(q['model'])
        opt.load_state_dict(q['optimizer'])
        torch.set_rng_state(q['rng'])
        record=q['record']
    else:save(model,a.out/'initial.safetensors',info)
    print(a.kind,a.method,stats,digest,len(record),flush=True)
    for j in range(len(record),a.epochs):
        for group in opt.param_groups:group['lr']=a.lr*(.08+.92*math.cos(.5*math.pi*j/a.epochs)**2)
        tr=epoch(model,opt,rows,a,j)
        dev=epoch(model,None,hold,a,j)
        record.append(dict(epoch=j,train=tr,validation=dev))
        print(j,round(tr['loss'],3),result(dev),round(tr['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=path.with_suffix('.partial')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                      record=record,stamp=info),tmp)
        tmp.replace(path)
        if j+1==a.stop:return
    for k in ('last','int8'):save(model,a.out/(k+'.safetensors'),info,k=='int8')
    test={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        net,stamp=recover(f)
        require(stamp['meta']==info,'export')
        measured=epoch(net,None,hold,a,a.epochs)
        print(k,result(measured),flush=True)
        test[k]=dict(sha=sha(f.read_bytes()),results=measured)
    write(a.out/'metrics.json',dict(config=info,stats=stats,log=record,check=test,
             cpu=cpu()-t,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','traces','signals','feedback','out'):p.add_argument(key,type=Path)
    p.add_argument('--kind',choices=('full','unpriced','template','local'),default='full')
    p.add_argument('--method',choices=('joint','immediate','shuffled','no-feedback','proxy'),default='joint')
    for k,v in dict(epochs=24,seed=4883,lr=.002,width=64,repeats=2,batch=32,end=1024,
                   measured=128,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())

