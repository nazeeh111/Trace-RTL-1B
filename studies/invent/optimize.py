"""Regress within-design intervention values on paired response graphs."""
from interaction import (Path,raw,sha,json,Interaction,torch,F,nn,np,require,digits,
                         describe,save,restore,code as learned)
from teach import (restore as relation,load,db_open,argparse,config,
                  code as instructor,zlib,random,Counter,score,resource,cpu,time)
from audit import write
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+learned().encode())


def datum(r,t):
    values=relation(r)
    a,e,ix,_=describe(values,r['width'])
    records=t['options']
    signs=np.array([digits(v['bits'],len(values)) for v in records],np.float32)[:,ix].copy()
    costs=np.array([score(y['options'][0][2])/r['width'] for y in records],np.float32)
    direct=np.array([min(y['prices']) for y in records],np.float32)
    return a,e,signs,costs,direct


def dataset(a):
    d=db_open(a.data)
    b=load(a.book)
    cfg=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(cfg==config(b,argparse.Namespace(**cfg)),'teacher configuration')
    rows=[]
    labels=[]
    for key,n in [('train',a.train),('selection',a.valid)]:
        batch=[]
        for i,r in enumerate(b['parts'][key][:n]):
            hit=d.execute('select item from attempts where parent=? and fold=? and idx=?',
                          (r['digest'],key,i)).fetchone()
            require(hit,f'missing {key} {i}')
            q=json.loads(zlib.decompress(hit[0]))
            require(q['digest']==r['digest'],'record')
            labels.append(sha(raw([r['digest'],q['options']])))
            batch.append(datum(r,q))
        require(len(batch)==n,'incomplete panel')
        rows.append(batch)
    return *rows,sha(raw(labels))


def batches(lst,a,idx,train):
    rng=random.Random(a.seed*13+idx)
    bins=defaultdict(list)
    for row in lst:bins[len(row[0]),len(row[2])].append(row)
    parts=[]
    for v in bins.values():
        if train:rng.shuffle(v)
        for j in range(0,len(v),a.batch):parts.append(v[j:j+a.batch])
    if train:rng.shuffle(parts)
    for part in parts:
        yield tuple(torch.from_numpy(np.stack(field)) for field in zip(*part,strict=True))


def metrics(net,a,batch,train):
    atoms,edges,signs,costs,coarse=batch
    out=net(atoms,edges,signs)
    target=costs
    if a.lesson=='coarse':target=coarse/2.5
    elif a.lesson=='shuffled' and train:target=costs.gather(1,torch.rand_like(costs).argsort(1))
    z=target-target.mean(1,keepdim=True)
    pred=out-out.mean(1,keepdim=True)
    if a.lesson=='imitate':loss=F.cross_entropy(-pred,target.argmin(-1))
    else:
        mse=F.smooth_l1_loss(pred,z)
        dist=(-z/.65).softmax(-1)
        rank=-(dist*(-pred/.65).log_softmax(-1)).sum(-1).mean()
        loss=rank+1.5*mse
    index=out.argmin(1,keepdim=True)
    lo=costs.min(1).values
    err=costs.gather(1,index).flatten()-lo
    classical=costs.gather(1,coarse.argmin(-1,keepdim=True)).flatten()-lo
    n=len(out)
    stats=Counter(n=n,slots=out.numel(),loss=float(loss.detach())*n,hit=int((err<1.e-5).sum()),
          cost=float(lo.sum()),regret=float(err.sum()),base=float((costs[:,0]-lo).sum()),
          uniform=float((costs.mean(1)-lo).sum()),coarse=float(classical.sum()),
          win=int((err<classical).sum()),lose=int((err>classical).sum()))
    return loss,stats


def one(net,optimizer,buf,a,i):
    t=cpu()
    net.train(optimizer is not None)
    total=Counter()
    with torch.set_grad_enabled(optimizer is not None):
        for group in batches(buf,a,i,optimizer is not None):
            if optimizer:optimizer.zero_grad(set_to_none=True)
            loss,terms=metrics(net,a,group,optimizer is not None)
            if optimizer:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            total.update(terms)
    return dict(total,cpu=cpu()-t)


def info(terms):
    return [round(terms['loss']/terms['n'],3),terms['hit'],terms['n'],
        *(round(terms[k],3) for k in ('regret','base','uniform','coarse'))]


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=cpu()
    wall=time.monotonic()
    x,v,stamp=dataset(a)
    cfg=dict(engine=code(),stamp=stamp,**{k:v for k,v in vars(a).items()
             if k not in ('data','book','out','stop')})
    model=Interaction(a.width,a.depth,not a.flat,a.features)
    size=sum(z.numel() for z in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),weight_decay=.01)
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/'resume.pt'
    log=[]
    if checkpoint.exists():
        rec=torch.load(checkpoint,map_location='cpu',weights_only=True)
        require(rec['cfg']==cfg,'checkpoint changed')
        opt.load_state_dict(rec['opt'])
        model.load_state_dict(rec['model'])
        torch.random.set_rng_state(rec['rng'])
        log=rec['log']
    else:save(model,a.out/'initial.safetensors',cfg)
    print('start',stamp,size,len(x),len(v),a.lesson,len(log),flush=True)
    for i in range(len(log),a.epochs):
        for group in opt.param_groups:group['lr']=float(a.lr*(.1+.9*np.cos(1.57079632679*i/a.epochs)**2))
        train=one(model,opt,x,a,i)
        dev=one(model,None,v,a,i)
        log.append(dict(epoch=i,train=train,validation=dev))
        print(i,info(train),info(dev),round(train['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        temp=checkpoint.with_suffix('.partial')
        torch.save(dict(cfg=cfg,opt=opt.state_dict(),model=model.state_dict(),log=log,
                        rng=torch.random.get_rng_state()),temp)
        temp.replace(checkpoint)
        if a.stop and i+1==a.stop:return
    for k in ('last','int8'):save(model,a.out/(k+'.safetensors'),cfg,k=='int8')
    checks={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        net,h=restore(f)
        require(cfg==h['meta'],'checkpoint mismatch')
        checks[k]=dict(metrics=one(net,None,v,a,a.epochs),sha=sha(f.read_bytes()))
    print('result',{k:info(y['metrics']) for k,y in checks.items()},flush=True)
    write(a.out/'scores.json',dict(config=cfg,parameters=size,log=log,checks=checks,
        cpu=cpu()-start,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--features',choices=['all','relation','prices'],default='all')
    p.add_argument('--lesson',choices=['value','imitate','coarse','shuffled'],default='value')
    p.add_argument('--flat',action='store_true')
    for k,v in dict(train=224,valid=64,epochs=16,batch=32,width=32,depth=2,
                     seed=887,lr=.002,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
