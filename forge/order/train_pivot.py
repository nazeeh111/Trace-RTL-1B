"""Distill changes in the best variable order under each basis intervention."""
from pivot import KIND,signature,Pivot,estimate,inputs,np,torch,Path
from teach_coordinates import read_blocks,read_db,code,h,time,argparse,resource
from learn_order import save,store,sha,random,math,hashlib,Counter,defaultdict

def shortlist(tag,x,c,count):
    w=x.shape[1]
    rng=np.random.default_rng(int(tag[:12],16))
    fee=1+w*(w-1)
    best=[np.argmin(c[1:fee])+1,np.argmin(c[fee:])+fee]
    sel={0,*best,*np.argsort(c[1:],kind='stable')[:4]+1}
    for name in ('first','variation','reuse','depend'):
        sel.update(np.argsort(estimate(x,name)[1:],kind='stable')[:2]+1)
    for j in rng.permutation(len(c)):
        if len(sel)>=count:break
        sel.add(j)
    if len(sel)!=count:raise ValueError('sample count')
    return np.array(sorted(sel),np.int64)

def samples(db,fold,count,cap):
    result=defaultdict(list)
    digest=hashlib.sha256()
    for _,tag,n,k,(x,c,_),_,_ in read_blocks(db,fold,count):
        sel=shortlist(tag,x,c,cap) if cap else np.arange(len(c))
        digest.update((tag+k).encode())
        result[n].append((x[sel],sel,c[sel]))
    return digest.hexdigest(),{n:tuple(torch.from_numpy(np.stack(s).astype(t))
        for s,t in zip(zip(*groups),(np.int16,np.int64,np.int32),strict=True)) for n,groups in result.items()}

def step(net,x,sel,cost):
    src=inputs(x,sel)
    delta=net(*src)
    target=cost.float()-cost[:,:1].float()
    if net.mode=='shuffle' and net.training:
        # Shuffle costs relative to the baseline, within a width stratum.
        target=target.roll(1,0)
    scale=src[-1].sqrt()*1.75
    gap=target-target.amin(1,keepdim=True)
    norm=(delta-target)/scale
    robust=torch.nn.functional.smooth_l1_loss(norm,torch.zeros_like(norm),reduction='none')
    near=robust.mean(1)+robust.gather(1,target.argmin(1,keepdim=True)).flatten()
    lp=(-delta/scale).log_softmax(1)
    ce=-((-gap/scale).softmax(1)*lp).sum(1)
    loss=ce+.4*near
    with torch.no_grad():
        chosen=delta[:,1:].topk(3,dim=1,largest=False).indices+1
        best=target.gather(1,chosen).amin(1).clamp_max(0.)
        first=target.gather(1,delta.argmin(1,keepdim=True)).flatten()
        oracle=target.amin(1)
        stats=Counter(loss=float(loss.sum()),original=int(cost[:,0].sum()),saved=-int(best.sum()),
                      first=-int(first.sum()),possible=-int(oracle.sum()),wins=int((best<0).sum()),
                      exact=int((best==oracle).sum()),queries=len(x))
    return loss.mean(),stats

def epoch(data,size,net,seed,opt=None):
    net.train(opt is not None)
    gen=torch.Generator().manual_seed(seed)
    groups=[(n,t) for n in sorted(data) for t in torch.randperm(len(data[n][0]),generator=gen).split(size)]
    random.Random(seed).shuffle(groups)
    log=Counter()
    with torch.set_grad_enabled(opt is not None):
        for n,ix in groups:
            if opt:opt.zero_grad(set_to_none=True)
            x,ids,cost=[a.index_select(0,ix) for a in data[n]]
            loss,stats=step(net,x,ids,cost)
            if opt:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            log.update(stats)
    return dict(log,mean_loss=log['loss']/log['queries'])

def train(args,manifest,fit,dev,seed,mode,load):
    dst=args.out/f'{mode}-{seed}'
    dst.mkdir(exist_ok=True,parents=True)
    config=dict(mode=mode,width=args.width)
    meta=dict(kind=KIND,seed=seed,config=config,manifest=manifest,code=signature(),labels=code(),
         training=sha(Path(__file__)),epochs=args.epochs,batch=args.batch,rate=args.lr,sample=args.sample)
    if (dst/'report.json').exists():
        import json
        doc=json.loads((dst/'report.json').read_text())
        if doc['meta']!=meta or doc['best']!=sha(dst/'best.safetensors'):raise ValueError('old training')
        return True
    tic=time.process_time();w=time.monotonic()
    torch.manual_seed(seed)
    net=Pivot(**config)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.003,foreach=False)
    logs=[];best=None;prev=[0.,0.]
    state=dst/'recovery.pt'
    if state.exists():
        ckpt=torch.load(state,map_location='cpu',weights_only=True)
        if ckpt['meta']!=meta:raise ValueError('incompatible training')
        net.load_state_dict(ckpt['net'])
        opt.load_state_dict(ckpt['optimizer'])
        logs,best,prev=ckpt['history'],ckpt['best'],ckpt['time']
        print('restored',mode,seed,len(logs),flush=True)
    else:store(dst/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
    def elapsed():return [time.process_time()-tic+prev[0],time.monotonic()-w+prev[1]]
    for i in range(len(logs),args.epochs):
        opt.param_groups[0]['lr']=args.lr*(.08+.92*math.cos(math.pi*i/(2*args.epochs))**2)
        y=epoch(fit,args.batch,net,100*seed+i,opt)
        val=epoch(dev,6,net,822)
        metric=(-val['saved'],-val['first'],val['mean_loss'])
        logs.append(dict(epoch=i+1,fit=y,dev=val,time=elapsed()))
        if best is None or metric<best:
            best=metric
            store(dst/'best.safetensors',net.state_dict(),dict(meta,epoch=i+1))
        tmp=state.with_suffix('.partial')
        torch.save(dict(meta=meta,net=net.state_dict(),optimizer=opt.state_dict(),
            best=best,history=logs,time=elapsed()),tmp)
        tmp.replace(state)
        print(mode,seed,i+1,val['saved'],val['first'],val['possible'],list(map(round,elapsed())),flush=True)
        if i+1==args.until:return False
    last=store(dst/'final.safetensors',net.state_dict(),dict(meta,epoch=args.epochs))
    save(dst/'report.json',dict(meta=meta,best=sha(dst/'best.safetensors'),final=last,
        history=logs,time=elapsed(),load=load,gpu_seconds=0,parameters=sum(v.numel() for v in net.parameters()),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return True

def run(args):
    if not 16<=args.sample<=64 or args.batch<=0 or args.epochs<=0:raise ValueError('configuration')
    torch.set_num_threads(1)
    db,src,cfg=read_db(args.source)
    t=time.process_time();w=time.monotonic()
    n=args.preview or cfg['fit']
    m=args.dev_preview or cfg['dev']
    fit_key,fit=samples(db,'fit',n,args.sample)
    dev_key,dev=samples(db,'dev',m,0)
    data=dict(source=src,fit=n,dev=m,train_key=fit_key,dev_key=dev_key)
    load=[time.process_time()-t,time.monotonic()-w]
    db.close()
    print('loaded',data,load,flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            if not train(args,data,fit,dev,seed,mode,load):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','out'):p.add_argument(name,type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[68,413,862])
    p.add_argument('--modes',nargs='+',default=['delta','single','linear','blind','shuffle'])
    p.add_argument('--lr',type=float,default=.004)
    for name,val in dict(epochs=10,batch=96,sample=32,width=32,preview=0,dev_preview=0,until=0).items():
        p.add_argument('--'+name,type=int,default=val)
    run(p.parse_args())
