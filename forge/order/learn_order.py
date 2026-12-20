"""Learn cost-to-go from exact, shared multi-output elimination costs."""
from axis_model import KIND,torch,np,signature,Exchange,store,inputs,sha
from problems import start,examples,version
from pathlib import Path
from collections import Counter,defaultdict
import argparse,time,random,hashlib,math,json,resource

def save(path,item):
    f=path.with_suffix('.partial')
    f.write_text(json.dumps(item,sort_keys=True,indent=2,allow_nan=False)+'\n')
    f.replace(path)

def prepare(db,fold):
    digest=hashlib.sha256()
    by=defaultdict(list)
    for tag,raw,q in examples(db,fold):
        digest.update(tag.encode()+raw.tobytes()+q.tobytes())
        by[len(q)].append((raw,q))
    data={}
    for n,rows in by.items():
        raw,values=[torch.as_tensor(np.stack(v).astype(np.float32)) for v in zip(*rows)]
        data[n]=(*inputs(raw),values)
    return dict(fold=fold,manifest=digest.hexdigest(),sizes={str(n):len(v) for n,v in by.items()},
                count=sum(map(len,by.values()))),data

def batch(data,seed,count):
    gen=torch.Generator().manual_seed(seed)
    groups=[(n,idx) for n in sorted(data) for idx in torch.randperm(len(data[n][0]),generator=gen).split(count)]
    random.Random(seed).shuffle(groups)
    for n,idx in groups:yield tuple(v.index_select(0,idx) for v in data[n])

def step(net,row):
    x,a,q=row
    pred=net(x,a)
    gap=q-q.amin(1,keepdim=True)
    cost=(gap/q.amin(1,keepdim=True).clamp_min(4.)).clamp_max(1.)
    # Marginal probability of any optimal action and a centered objective
    # that retains the magnitude of each teacher's future cost difference.
    logits=-pred
    lp=logits.log_softmax(1)
    loss=-lp.masked_fill(gap!=0,-torch.inf).logsumexp(1)
    error=pred-12.*cost
    fit=torch.nn.functional.smooth_l1_loss(error,error.mean(1,keepdim=True).expand_as(error),reduction='none')
    total=loss+.18*fit.mean(1)
    with torch.no_grad():
        pick=gap.gather(1,pred.argmin(1,keepdim=True))
        info=Counter(rows=len(x),loss=float(total.sum()),excess=int(pick.sum()),
                     optimal=int((pick==0).sum()),minimum=int(q.amin(1).sum()))
    return total.mean(),info

def epoch(net,data,seed,count,optimizer=None):
    net.train(optimizer is not None)
    result=Counter()
    with torch.set_grad_enabled(optimizer is not None):
        for row in batch(data,seed,count):
            if optimizer:optimizer.zero_grad(set_to_none=True)
            loss,info=step(net,row)
            if not torch.isfinite(loss):raise ArithmeticError('ordering loss')
            if optimizer:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            result.update(info)
    return dict(result,accuracy=result['optimal']/result['rows'],gap=result['excess']/result['minimum'],
                mean_loss=result['loss']/result['rows'])

def train(args,mode,seed,manifest,fit,dev):
    path=args.out/(mode+'-'+str(seed))
    path.mkdir(parents=True,exist_ok=True)
    config=dict(mode=mode,width=args.width)
    meta=dict(kind=KIND,code=signature(),data=version(),training=sha(Path(__file__)),seed=seed,
              config=config,epochs=args.epochs,rate=args.lr,batch=args.batch,manifest=manifest)
    t=time.process_time();w=time.monotonic()
    torch.manual_seed(seed)
    net=Exchange(**config)
    optim=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.001)
    progress=path/'recovery.pt'
    logs=[];best=None;prev=[0.,0.]
    if progress.exists():
        s=torch.load(progress,map_location='cpu',weights_only=True)
        if s['meta']!=meta:raise ValueError('changed model')
        net.load_state_dict(s['state']);optim.load_state_dict(s['optim'])
        logs=s['rows'];best=s['best'];prev=s['time']
        print('recovered',mode,seed,len(logs),flush=True)
    else:store(path/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
    def elapsed():return [time.process_time()-t+prev[0],time.monotonic()-w+prev[1]]
    for i in range(len(logs),args.epochs):
        lr=args.lr*(.1+.9*math.cos(i*math.pi/(2*args.epochs))**2)
        for group in optim.param_groups:group['lr']=lr
        fitrec=epoch(net,fit,100*seed+i,args.batch,optim)
        development=epoch(net,dev,91,args.batch)
        logs.append(dict(epoch=i+1,lr=lr,fit=fitrec,dev=development,time=elapsed()))
        criterion=(development['gap'],development['mean_loss'])
        if best is None or criterion<best:
            best=criterion
            store(path/'best.safetensors',net.state_dict(),dict(meta,epoch=i+1))
        tmp=progress.with_suffix('.partial')
        torch.save(dict(meta=meta,state=net.state_dict(),optim=optim.state_dict(),rows=logs,
                   best=best,time=elapsed()),tmp)
        tmp.replace(progress)
        print(mode,seed,i+1,round(development['gap'],6),round(development['accuracy'],6),
              list(map(round,elapsed())),flush=True)
        if i+1==args.until:return False
    last=store(path/'final.safetensors',net.state_dict(),dict(meta,epoch=args.epochs))
    save(path/'report.json',dict(meta=meta,time=elapsed(),history=logs,best=sha(path/'best.safetensors'),
         final=last,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         parameters=sum(p.numel() for p in net.parameters()),gpu_seconds=0))
    return True

def run(args):
    torch.set_num_threads(1)
    db=start(args.source)
    t=time.process_time();w=time.monotonic()
    a,x=prepare(db,'fit');b,y=prepare(db,'dev');db.close()
    print('samples',a,b,time.process_time()-t,time.monotonic()-w,flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            if not train(args,mode,seed,[a,b],x,y):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('source','out'):p.add_argument(n,type=Path)
    p.add_argument('--modes',nargs='+',default=['paired','local','linear'])
    p.add_argument('--seeds',nargs='+',type=int,default=[17,504,830])
    p.add_argument('--lr',type=float,default=.0045)
    for f,k in dict(width=40,batch=256,epochs=18,until=0).items():p.add_argument('--'+f,type=int,default=k)
    run(p.parse_args())
