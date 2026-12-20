"""Pretrain a permutation-equivariant action Transformer from scratch.

The large shape uses the same model and objective. Select it explicitly.
The data source is a versioned DAG action stream, not a text corpus.
"""
from operand import Operands,DENSE,fingerprint,KIND
from adapt_deep import data,save_state
from package import read,store,quantize_model
from collections import defaultdict
import torch,json,math,time,hashlib,shutil,resource,random,argparse
from pathlib import Path

def size(cfg):
    with torch.device('meta'):net=Operands(**cfg)
    return sum(p.numel() for p in net.parameters())

def prepare(samples):
    result={}
    for fold,rows in samples.items():
        groups=defaultdict(list)
        for r in rows:
            for n,(x,y) in r.values.items():
                m=n*(n-1)*5//2
                groups[n].append((x.view(-1,m,x.size(1)),y.view(-1,m)))
        result[fold]={}
        for n,parts in sorted(groups.items()):
            x,y=zip(*parts)
            result[fold][n]=torch.cat(x),torch.cat(y)
    return result

def schedule(groups,batch,epoch=None):
    order=[]
    r=random.Random(epoch)
    g=torch.Generator()
    if epoch is not None:g.manual_seed(epoch)
    for n,(x,_) in groups.items():
        ids=torch.arange(len(x)) if epoch is None else torch.randperm(len(x),generator=g)
        for ix in ids.split(batch):
            order.append((n,ix))
    if epoch is not None:r.shuffle(order)
    return order

def step(net,x,y,n,device,ablate=False):
    logits=net(x.to(device),n,mask_context=ablate)
    y=y.to(device)
    if not y.any(1).all():raise ValueError('invalid target')
    lp=logits.log_softmax(1)
    loss=-lp.masked_fill(~y,-1.e4).logsumexp(1)
    with torch.no_grad():
        k=logits.topk(min(5,logits.shape[1]),1).indices
        hits=y.gather(1,k)
        row=torch.stack([loss.sum(),hits[:,0].sum(),hits.any(1).sum()]).tolist()
    return loss.mean(),[len(x),len(x)*2*n,len(x)*y.size(1),*row]

class Totals:
    def __init__(self,values=None):self.values=values or [0]*6
    def update(self,values):
        self.values=[a+b for a,b in zip(self.values,values,strict=True)]
    def info(self):
        n,t,a,cost,k,m=self.values
        return dict(states=n,tokens=t,actions=a,loss=round(cost/n,6),
                    top1=round(k/n,6),top5=round(m/n,6))

@torch.inference_mode()
def evaluate(net,groups,batch,device,ablate=False):
    net.eval()
    stats=Totals()
    for n,ix in schedule(groups,batch):
        x,y=groups[n]
        stats.update(step(net,x[ix],y[ix],n,device,ablate)[1])
    return stats.info()

def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def host_bytes():
    with Path('/proc/meminfo').open() as f:
        for line in f:
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise ValueError('RAM capacity unavailable')

def capacity(cfg,target,device,batch):
    k=size(cfg)
    # Per in-flight fit. AdamW step, four standalone exports, two copies
    # of an atomic training checkpoint. Include token and activation space.
    n=40*batch
    needed=20*k+cfg['depth']*n*cfg['width']*80+1024**3
    disk=42*k+1024**2
    free=host_bytes() if device=='cpu' else torch.cuda.mem_get_info()[0]
    return dict(config=cfg,parameters=k,available=free,estimate=needed,
                disk_available=shutil.disk_usage(target).free,disk_estimate=disk)

def train(args,cfg,seed,path,snapshot,groups,loading):
    path.mkdir(exist_ok=True,parents=True)
    device=args.device
    start=time.process_time();tic=time.monotonic()
    check=capacity(cfg,path,device,args.batch)
    if check['estimate']>check['available'] or check['disk_estimate']>check['disk_available']:
        raise MemoryError('insufficient free space for the requested shape')
    print('capacity',check,flush=True)
    torch.manual_seed(seed)
    model=Operands(**cfg)
    trainset=groups['fit']
    model.calibrate(torch.cat([x.flatten(0,1)[::23] for x,_ in trainset.values()]))
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.02,betas=(.9,.97),foreach=False)
    hp={k:getattr(args,k) for k in ('epochs','stop','device','lr','batch','seed','threads')}
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta=dict(kind=KIND,config=cfg,code=fingerprint(),training=code,control=hp,parameters=check['parameters'],
              manifest=snapshot['manifest'],decoder=snapshot['decoder'] if cfg['mode']=='prior' else None)
    pathck=path/'resume.pt'
    history=[];best=math.inf
    epoch=cursor=updates=0
    stats=Totals()
    previous=[0.,0.];fitcost=[0.,0.]
    if pathck.exists():
        state=torch.load(pathck,map_location='cpu',weights_only=True)
        if state['meta']!=meta:raise ValueError('changed inputs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['opt'])
        history=state['history'];epoch=state['epoch'];best=state['best']
        cursor=state['cursor'];updates=state['updates'];previous=state['cumulative']
        fitcost=state['fitcost'];stats=Totals(state['partial'])
        print('recovered',updates,epoch,cursor,flush=True)
        del state
    else:store(path/'initial.safetensors',model.state_dict(),dict(meta,epoch=0))
    def durations():
        return [time.process_time()-start+previous[0],time.monotonic()-tic+previous[1]]
    def save():
        save_state(pathck,dict(meta=meta,model=model.state_dict(),opt=optimizer.state_dict(),history=history,
                 epoch=epoch,cursor=cursor,updates=updates,best=best,partial=stats.values,
                 cumulative=durations(),fitcost=fitcost))
    batch=args.batch
    nsteps=len(schedule(trainset,batch))*args.epochs
    while epoch<args.epochs:
        model.train()
        tasks=schedule(trainset,batch,seed*1009+epoch)
        for n,ix in tasks[cursor:]:
            t=time.process_time();w=time.monotonic()
            x,y=trainset[n]
            lr=args.lr*min(1.,(updates+1)/min(80.,max(nsteps*.05,1.)))*(.55+.45*math.cos(math.pi*updates/nsteps))
            optimizer.param_groups[0]['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss,entry=step(model,x[ix],y[ix],n,device)
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            optimizer.step()
            if device!='cpu':torch.cuda.synchronize()
            fitcost[0]+=time.process_time()-t;fitcost[1]+=time.monotonic()-w
            stats.update(entry)
            updates+=1;cursor+=1
            if updates%args.every==0 or args.until==updates:
                save()
                print('step',updates,epoch,cursor,'norm',round(norm,5),stats.info(),
                      'rss',memory(),'cpu,wall',list(map(round,durations())),flush=True)
                if updates==args.until:return
        valid=evaluate(model,groups['dev'],batch,device)
        history.append(dict(epoch=epoch+1,updates=updates,train=stats.info(),dev=valid,
                            cpu_wall=[round(v,5) for v in durations()],peak_kib=memory()))
        print('epoch',history[-1],flush=True)
        stats=Totals()
        epoch+=1;cursor=0
        if valid['loss']<best:
            best=valid['loss']
            store(path/'best.safetensors',model.state_dict(),dict(meta,epoch=epoch))
        save()
    store(path/'final.safetensors',model.state_dict(),dict(meta,epoch=epoch))
    chosen,state=read(path/'best.safetensors')
    model.load_state_dict(state)
    rows={}
    rows['trained']=evaluate(model,groups['mixed'],batch,device)
    rows['no_context']=evaluate(model,groups['mixed'],batch,device,True)
    if check['parameters']<=20_000_000:
        rows['int8']=evaluate(quantize_model(model.cpu()),groups['mixed'],batch,'cpu')
    tokens=sum(row['train']['tokens'] for row in history)
    actions=sum(row['train']['actions'] for row in history)
    record=dict(meta=meta,capacity=check,best_epoch=chosen['epoch'],data=snapshot,history=history,mixed=rows,
                cpu_wall=durations(),load=loading,peak_kib=memory(),fit_cpu_wall=fitcost,
                tokens=tokens,actions=actions,tokens_per_second=tokens/fitcost[1],
                actions_per_second=actions/fitcost[1],gpu_peak=torch.cuda.max_memory_allocated() if device!='cpu' else 0)
    (path/'report.json').write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('mixed',rows,'throughput',tokens/fitcost[1],'best',chosen['epoch'],flush=True)

def run():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--modes',choices=['edge','scratch','prior'],nargs='+',default=['scratch'])
    for k,v in [('epochs',12),('width',96),('depth',3),('edge',32),('seed',327),('batch',128),
                ('heads',4),('threads',1),('stop',560),('every',200),('until',0)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.0017)
    p.add_argument('--dense',action='store_true')
    p.add_argument('--plan',action='store_true')
    args=p.parse_args()
    if min(args.epochs,args.batch,args.every,args.threads)<1:raise ValueError('budget')
    if args.dense and args.modes!=['scratch']:raise ValueError('scratch configuration')
    torch.set_num_threads(args.threads)
    configs=[DENSE] if args.dense else [dict(width=args.width,depth=args.depth,edge=args.edge,heads=args.heads,mode=m)
                                       for m in args.modes]
    if args.plan:
        for cfg in configs:
            print(json.dumps(capacity(cfg,Path.cwd(),args.device,args.batch)))
        return
    t=time.process_time();w=time.monotonic()
    samples,snapshot=data(args.source,args.stop)
    groups=prepare(samples)
    del samples
    loading=[time.process_time()-t,time.monotonic()-w]
    print('data',snapshot,loading,flush=True)
    for cfg in configs:
        path=args.out/(cfg['mode']+'-'+str(args.seed))
        train(args,cfg,args.seed,path,snapshot,groups,loading)

if __name__=='__main__':run()
