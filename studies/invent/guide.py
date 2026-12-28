"""Fit physical operators from complete circuit counterfactuals.

All variants for a given relation and local program stay in one row.
Absolute, intervention and individual-output losses are separable.
Shuffling is within a parent, and never used for evaluation.
"""
from synthesize import (Path,np,torch,raw,require,sha,cpu,json,features,nn,load,
               db_open,argparse,coordinates,random,assign,restore,zlib,unpack,
               code as decoder)
from arrival import F,read_policy,save,Arrival
from chunks import config,time,resource,Counter
from collections import defaultdict
from audit import write


def code():return sha(Path(__file__).read_bytes()+decoder().encode())


def datum(row,record):
    tag=record['local']
    vals=assign(restore(row),tag['bits'])
    w=row['width']
    xs=features(w,vals,unpack(tag['expr']))
    plans=[]
    costs=[]
    default=[]
    for k,v in sorted(record['arms'].items(),key=lambda t:(t[0]!='chain',t[0])):
        a=v['plan']['actions']
        if not a:continue
        result=record['metrics'][v['graph']]
        if 'error' in result:return
        plans.append(coordinates(a))
        area=result['charges']
        delay=[2.-x for x in result['margin']]
        require(abs(sum(area)-result['area'])<1e-4 and abs(2.-max(delay)-result['slack'])<1e-6,
                'broken endpoint labels')
        costs.append([area,delay])
        gates,levels=v['size']
        default.append([gates*.65/w,.45+.024*levels])
    require(len(plans)>=2 and len(plans[0])==w-1,'actions')
    return xs,np.array(plans,np.int64),np.array(costs,np.float32),np.array(default,np.float32)


def dataset(a):
    b=load(a.book)
    d=db_open(a.data)
    conf=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(conf==config(b,conf['samples']),'different process')
    parts=[]
    stamps=[]
    for key,n in [('train',a.train),('selection',a.valid)]:
        batch=[]
        for i,r in enumerate(b['parts'][key][:n]):
            v=d.execute('select item from attempts where idx=? and fold=? and parent=?',
                        (i,key,r['digest'])).fetchone()
            require(v,f'missing {key} {i}')
            q=json.loads(zlib.decompress(v[0]))
            require(q['parent']==r['digest'] and q['seal']==sha(raw(q['arms'])),'changed decisions')
            stamps.append(sha(raw([q['parent'],q['seal'],q['metrics']])))
            u=datum(r,q)
            if u is not None:batch.append(u)
        require(n>0 and len(batch)>.9*n,'not enough complete interventions')
        parts.append(batch)
    return *parts,sha(raw(stamps))


def groups(rows,a,i,fit):
    bins=defaultdict(list)
    for z in rows:bins[len(z[1][0])].append(z)
    rng=random.Random(a.seed+i*509)
    todo=[]
    for x in bins.values():
        if fit:rng.shuffle(x)
        for k in range(0,len(x),a.batch):
            todo.append(x[k:k+a.batch])
    if fit:rng.shuffle(todo)
    for group in todo:yield tuple(torch.from_numpy(np.stack(v)) for v in zip(*group,strict=True))


def huber(x):return F.smooth_l1_loss(x,torch.zeros_like(x))


def objective(net,batch,lesson,train):
    context,plan,values,proxy=batch
    if lesson=='constant':
        c=torch.zeros_like(context)
        c[:,7]=context[:,7]
        context=c
    area,delay=net(context,plan)
    n,p,w=area.shape
    actual_a=values[:,:,0,:]
    actual_d=values[:,:,1,:]
    y,z=actual_a,actual_d
    if lesson=='shuffled' and train:
        pick=torch.rand(n,p).argsort(-1)
        idx=torch.arange(n)[:,None]
        y,z=y[idx,pick],z[idx,pick]
    avg,worst=y.mean(-1),z.amax(-1)
    if lesson=='proxy':avg,worst=proxy.unbind(-1)
    a=area.mean(-1)
    d=delay.amax(-1)
    def center(t):return t-t.mean(-1,keepdim=True)
    total=huber((a-avg)/1.35)+huber((d-worst)/.22)
    intervention=huber(center(a-avg)/.55)+huber(center(d-worst)/.10)
    pins=huber((area-y)/5.)+huber((delay-z)/.16)+huber(center(delay-z)/.11)
    value=total
    if lesson!='marginal':value=value+1.25*intervention
    if lesson not in ('scalar','proxy'):value=value+.75*pins
    with torch.no_grad():
        real=actual_d.amax(-1)
        paid=actual_a.mean(-1)
        # Held-out predictive diagnostics on the same precomputed plans.
        # These are not results for synthesized new decisions.
        def mae(t):return float(t.abs().mean())*n
        mask=(real>2.)
        terms=Counter(n=n,attempts=n*p,pins=n*p*w,loss=float(value.detach())*n,
                  area=mae((a/paid-1.)*100),slack=mae(d-real),endpoint=mae(actual_d-delay),
                  delta_area=mae(center(a-paid)),delta_time=mae(center(d-real)),
                  misses=int(mask.sum()),caught=int(((d>2.)&mask).sum()),
                  false=int(((d>2.)&(~mask)).sum()))
    return value,terms


def one(net,optimizer,rows,a,i):
    t=cpu()
    net.train(optimizer is not None)
    total=Counter()
    with torch.set_grad_enabled(optimizer is not None):
        for batch in groups(rows,a,i,optimizer is not None):
            if optimizer:optimizer.zero_grad(set_to_none=True)
            loss,terms=objective(net,batch,a.lesson,optimizer is not None)
            if optimizer:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
            total.update(terms)
    return dict(total,cpu=cpu()-t)


def info(r):
    return [round(r[k]/r['n'],4) for k in ('loss','area','slack','endpoint','delta_area','delta_time')]+[
         r[k] for k in ('caught','misses','false')]


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=cpu()
    wall=time.monotonic()
    x,v,stamp=dataset(a)
    cfg=dict(engine=code(),stamp=stamp,**{k:v for k,v in vars(a).items()
             if k not in ('data','book','out','stop')})
    model=Arrival(a.width,a.depth)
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
        net,h=read_policy(f)
        require(cfg==h['meta'],'checkpoint mismatch')
        checks[k]=dict(metrics=one(net,None,v,a,a.epochs),sha=sha(f.read_bytes()))
    print('result',{k:info(y['metrics']) for k,y in checks.items()},flush=True)
    write(a.out/'scores.json',dict(config=cfg,parameters=size,log=log,checks=checks,
        cpu=cpu()-start,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--lesson',choices=['full','marginal','scalar','constant','shuffled','proxy'],default='full')
    for k,v in dict(train=256,valid=80,epochs=32,batch=24,width=48,depth=2,
                     seed=839,lr=.002,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
