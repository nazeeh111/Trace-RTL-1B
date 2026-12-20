"""Train and test conditional area predictions with root-level episodes."""
from posterior import Price,condition,signature,code,TYPE,torch,F,Path,sha,np
from package import store,read,quantize_model
import time,json,math,sqlite3,hashlib,resource,random,argparse
from collections import defaultdict,Counter

def load(args):
    with sqlite3.connect(f'file:{args.input}?mode=ro',uri=True) as db:
        if db.execute('select version from config').fetchone()!=(signature(),):
            raise ValueError('descriptor version')
        if db.execute('select max(seed) from graphs').fetchone()[0]<args.stop-2:
            raise ValueError('incomplete data')
        rows=db.execute('select id,seed,kind,fold,area,delay,features,channels,nodes from graphs '
                        'where seed<? order by seed,id',(args.stop,)).fetchall()
    groups=defaultdict(list)
    metadata=hashlib.sha256();included=Counter()
    for tag,seed,kind,fold,c,d,x,z,n in rows:
        if (kind in ('mix','blend'))!=(fold=='mixed'):raise ValueError('family split')
        if not 0<c<1.e7 or not 0<d<100:raise ValueError('invalid timing or area')
        metadata.update((tag+repr((seed,kind,fold,c,d))).encode()+x+z)
        groups[seed,fold].append((np.frombuffer(x,np.float32),np.frombuffer(z,np.float32),c,d,n))
    samples=defaultdict(lambda:defaultdict(list))
    for (seed,fold),rows in sorted(groups.items()):
        if len(rows)<2:continue
        samples[fold][len(rows)].append(rows)
        included[fold]+=1
        included[fold+'_programs']+=len(rows)
    streams={}
    for fold,groups in samples.items():
        packed={}
        for n,examples in sorted(groups.items()):
            table=[torch.as_tensor(np.array([[p[k] for p in r] for r in examples]),dtype=torch.float32)
                   for k in range(5)]
            packed[n]=tuple(table)
        streams[fold]=packed
    if set(streams)!={'fit','dev','mixed'}:raise ValueError('empty fold')
    return metadata.hexdigest(),included,streams

def batches(stream,batch,seed):
    rng=random.Random(seed)
    gen=torch.Generator().manual_seed(seed)
    out=[]
    for n,rows in stream.items():
        permutation=torch.rand(len(rows[0]),n,generator=gen).argsort(-1)
        for idx in torch.randperm(len(rows[0]),generator=gen).split(batch):
            out.append(tuple(x[idx[:,None],permutation[idx]] for x in rows))
    rng.shuffle(out)
    return out

def objective(net,batch):
    x,c,a,d,n=batch
    y=a.log()
    mu,K,delay=net(x,c)
    resid=y-mu
    m=mu.shape[1]
    # Gaussian log score and an area-weighted pair ranking loss.
    factors=torch.linalg.cholesky(K)
    u=torch.linalg.solve_triangular(factors,resid.unsqueeze(-1),upper=False)
    nll=.5*u.square().mean()+torch.log(factors.diagonal(dim1=-2,dim2=-1)).mean()
    def pairs(pred,label):
        observed=label[:,:,None]-label[:,None,:]
        diff=pred[:,:,None]-pred[:,None,:]
        weight=observed.abs().mul(12.).clamp_max(1.)
        return (weight*F.softplus(-observed.sign()*(diff/.05))).sum()/weight.sum().clamp_min(1.)
    rank=pairs(mu,y)
    fit=F.smooth_l1_loss(12.*mu,12.*y)
    if net.mode=='regression':nll=fit*0.
    if net.mode=='conditional':
        post,var=condition(mu,K,y,1)
        if m>2:rank=.5*(rank+pairs(post,y[:,1:]))
        fit=.5*(fit+F.smooth_l1_loss(12.*post,12.*y[:,1:]))
    return fit+.24*nll+.40*rank+.16*F.smooth_l1_loss(6.*delay,6.*d)

@torch.no_grad()
def evaluate(net,stream):
    net.eval()
    metrics=defaultdict(Counter)
    nll=0.
    def account(label,estimate,actual,delay,d,area):
        q=metrics[label]
        g=estimate.argmin(1)
        rows=torch.arange(len(g))
        picked=actual[rows,g]
        best=actual.amin(1)
        q.update(episodes=len(g),programs=estimate.numel(),regret=float((picked/best-1).sum()),
                 optimal=int((picked==best).sum()),timing_misses=int((d[rows,g]>2.).sum()))
        if delay is not None:q['delay']+=float((delay-d).abs().sum())
        if area:q['error']+=float((estimate/actual-1.).abs().sum())
        i,j=torch.triu_indices(estimate.shape[1],estimate.shape[1],offset=1)
        focus=(actual[:,i]/actual[:,j]-1.).abs()>.015
        delta=(estimate[:,i]-estimate[:,j])*(actual[:,i]-actual[:,j])
        q.update(pairs=int(focus.sum()),correct=float(((delta>0).float()+.5*(delta==0).float())[focus].sum()))
    for m,b in stream.items():
        x,c,a,d,n=b
        mu,K,delay=net(x,c)
        nll+=float(objective(net,b))*len(x)
        # Ordering is by circuit content hash. Every method scores the
        # identical suffix after the same zero, one or two support programs.
        for k in range(min(3,m-1)):
            mean,var=condition(mu,K,a.log(),k)
            name=str(k)+'-'
            actual=a[:,k:];timing=d[:,k:]
            account(name+'posterior',mean.exp(),actual,delay[:,k:],timing,True)
            if k:
                account(name+'prior',mu[:,k:].exp(),actual,delay[:,k:],timing,True)
                shuffled,_=condition(mu,K,mu+(a.log()-mu).roll(1,0),k)
                account(name+'shuffled',shuffled.exp(),actual,None,timing,True)
            account(name+'nodes',n[:,k:],actual,None,timing,False)
            account(name+'typed',c[:,k:,:5].sum(-1)*6.,actual,None,timing,True)
            account(name+'virtual',c[:,k:,8:14].sum(-1)*6.,actual,None,timing,True)
    report={}
    for label,q in metrics.items():
        n=q['episodes'];m=q['programs']
        report[label]=dict(episodes=n,programs=m,pairs=q['pairs'],
             accuracy=round(q['correct']/max(1,q['pairs']),7),optimal=q['optimal'],
             mean_regret=round(q['regret']/n,7),timing_misses=q['timing_misses'],
             area_mape=round(q['error']/m,7) if 'error' in q else None,
             delay_mae=round(q['delay']/m,7) if 'delay' in q else None)
    return dict(loss=round(nll/report['0-posterior']['episodes'],7),scores=report)

def train(args,seed,mode,groups,stamp,stats):
    torch.manual_seed(seed)
    t=time.process_time();w=time.monotonic()
    d=args.out/(mode+'-'+str(seed));d.mkdir(parents=True,exist_ok=True)
    cfg=dict(mode=mode,hidden=args.hidden,rank=args.rank,dim=250)
    model=Price(**cfg)
    model.calibrate(torch.cat([b[0].flatten(0,1) for b in groups['fit'].values()]))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.015,foreach=False)
    meta=dict(kind=TYPE,features=code(),config=cfg,manifest=stamp,training=sha(Path(__file__).read_bytes()),
              control=dict(seed=seed,stop=args.stop,lr=args.lr,epochs=args.epochs,batch=args.batch),
              parameters=sum(p.numel() for p in model.parameters()))
    ck=d/'resume.pt';hist=[];best=math.inf;previous=[0.,0.]
    if ck.exists():
        r=torch.load(ck,map_location='cpu',weights_only=True)
        if meta!=r['meta']:raise ValueError('changed settings')
        model.load_state_dict(r['model']);opt.load_state_dict(r['opt'])
        hist=r['history'];previous=r['elapsed'];best=r['best']
        print('recovered',mode,seed,len(hist),flush=True)
    else:store(d/'initial.safetensors',model.state_dict(),dict(meta,epoch=0))
    def duration():return [time.process_time()-t+previous[0],time.monotonic()-w+previous[1]]
    for epoch in range(len(hist),args.epochs):
        rate=args.lr*(.55+.45*math.cos(math.pi*epoch/args.epochs))
        for entry in opt.param_groups:entry['lr']=rate
        model.train()
        fit=0.;count=0
        for data in batches(groups['fit'],args.batch,seed*91+epoch):
            opt.zero_grad(set_to_none=True)
            loss=objective(model,data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            fit+=float(loss.detach())*len(data[0]);count+=len(data[0])
        dev=evaluate(model,groups['dev'])
        # Prefer low area regret on zero and one support examples, with
        # a smaller secondary penalty for absolute calibration error.
        score=sum(dev['scores'][k+'-posterior']['mean_regret']+
                  .14*dev['scores'][k+'-posterior']['area_mape'] for k in ('0','1'))
        if score<best:
            best=score
            store(d/'best.safetensors',model.state_dict(),dict(meta,epoch=epoch+1))
        hist.append(dict(epoch=epoch+1,train=round(fit/count,7),dev=dev['loss'],selection=score))
        tmp=ck.with_suffix('.part')
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),meta=meta,best=best,
                        history=hist,elapsed=duration()),tmp)
        tmp.replace(ck)
        if (epoch+1)%8==0 or args.until==epoch+1:print(mode,seed,hist[-1],flush=True)
        if args.until==epoch+1:return
    store(d/'final.safetensors',model.state_dict(),dict(meta,epoch=args.epochs))
    best,state=read(d/'best.safetensors')
    model.load_state_dict(state)
    mixed=evaluate(model,groups['mixed'])
    int8=evaluate(quantize_model(model),groups['mixed'])
    result=dict(meta=best,data=stats,history=hist,dev=evaluate(model,groups['dev']),mixed=mixed,int8=int8,
                cpu_wall=duration(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (d/'results.json').write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('complete',mode,seed,best['epoch'],result['cpu_wall'],
          {k:r['mean_regret'] for k,r in mixed['scores'].items() if k.startswith('1-')},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--modes',nargs='+',default=['conditional','independent','regression'])
    p.add_argument('--seeds',nargs='+',type=int,default=[211,557,831])
    for k,v in dict(stop=1200,batch=40,epochs=40,until=0,hidden=48,rank=6).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.002)
    args=p.parse_args()
    torch.set_num_threads(1)
    t=time.process_time();start=time.monotonic()
    stamp,stats,groups=load(args)
    print('loaded',stamp,stats,time.process_time()-t,time.monotonic()-start,flush=True)
    for seed in args.seeds:
        for mode in args.modes:train(args,seed,mode,groups,stamp,stats)
