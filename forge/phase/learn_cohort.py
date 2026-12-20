"""Train group-price models using only the training root families."""
from cohort import Price,KIND,signature,version,torch,Path,sha,np,read,quantize_model
from condition import batches
from package import store
from torch.nn import functional as F
from collections import Counter,defaultdict
import zlib,sqlite3,json,math,hashlib,time,argparse,resource

def dataset(args):
    h=hashlib.sha256();stats=Counter()
    inputs=defaultdict(lambda:defaultdict(list))
    t=time.process_time();w=time.monotonic()
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as db:
        if db.execute('select * from meta').fetchall()!=[(version(),)]:raise ValueError('cache identity')
        rows=db.execute('select seed,source,kind,fold,n,k,features from episodes where seed<? order by seed',(args.stop,))
        last=-1
        for seed,source,kind,fold,n,key,features in rows:
            if (kind in ('blend','mix'))!=(fold=='mixed') or seed<=last:raise ValueError('group split')
            raw=zlib.decompress(features)
            if sha(raw)!=key:raise ArithmeticError('features')
            h.update(repr((source,seed,kind,fold,n,key)).encode())
            last=seed
            if not n:continue
            u=np.frombuffer(raw,dtype='<f4').reshape(n,329)
            if np.any(~np.isfinite(u)) or not 2<=n<=32:raise ValueError('training sample')
            inputs[fold][n].append(u)
            stats[fold]+=1;stats[fold+'-graphs']+=n
    if last!=args.stop-1:raise ValueError('incomplete cache')
    streams=defaultdict(dict)
    for fold,groups in inputs.items():
        for n,units in sorted(groups.items()):
            u=torch.from_numpy(np.stack(units))
            area,delay,size,depth=u[:,:,322:326].unbind(-1)
            charges=u[:,:,326:]
            basis=u[:,:,250:322].reshape(len(units),n,3,24)
            if (not torch.allclose(charges.sum(-1),area,rtol=2.e-5) or
                    torch.any(area<=0) or torch.any(basis<0)):raise ValueError('invalid charges')
            streams[fold][n]=(u[:,:,:250],basis,area,delay,size,charges)
    if set(streams)!={'fit','dev','mixed'}:raise ValueError('need three splits')
    return h.hexdigest(),stats,streams,[time.process_time()-t,time.monotonic()-w]

def loss(net,batch):
    x,c,a,d,n,classes=batch
    y,t,parts,_=net(x,c)
    if net.mode=='shuffle':
        a,d,classes=(r.roll(1,1) for r in (a,d,classes))
    log_error=F.smooth_l1_loss(10*y.log(),10*a.log())
    time_error=F.smooth_l1_loss(5*t,5*d)
    model=log_error+.18*time_error
    if net.mode=='regression':return model
    # Errors in how credit migrates between stable and replaced signals
    # matter even for two circuits with identical total area.
    share=F.smooth_l1_loss(8*parts/a.unsqueeze(-1),8*classes/a.unsqueeze(-1))
    # Large relative losses are worse than many unresolved 1-cell ties.
    gap=a/a.amin(1,keepdim=True)-1.
    ranking=(torch.softmax(-y.log()/.057,dim=1)*gap.clamp_max(1.)).sum(1).mean()
    i,j=torch.triu_indices(y.shape[1],y.shape[1],offset=1)
    margin=(y[:,i].log()-y[:,j].log())-(a[:,i].log()-a[:,j].log())
    compare=F.smooth_l1_loss(15*margin,torch.zeros_like(margin))
    return .55*model+.24*share+.62*compare+3.*ranking

@torch.no_grad()
def evaluate(net,stream):
    net.eval()
    stats=defaultdict(Counter)
    for n,b in stream.items():
        x,c,a,d,size,classes=b
        y,t,parts,_=net(x,c)
        u=net(x,c,True)[0]
        i,j=torch.triu_indices(n,n,offset=1)
        for name,pred in [('aligned',y),('mask',u),('nodes',size),('raw',c.sum((-2,-1)))]:
            row=stats[name]
            chosen=pred.argmin(1)
            r=torch.arange(len(a))
            kept=a[r,chosen]
            best=a.amin(1)
            decisive=(a[:,i]/a[:,j]-1.).abs()>.015
            change=(pred[:,i]-pred[:,j])*(a[:,i]-a[:,j])
            correct=(((change>0).float()+.5*(change==0).float())[decisive]).sum()
            row.update(roots=len(a),graphs=a.numel(),regret=float((kept/best-1).double().sum()),
                       first=float(a[:,0].double().sum()),chosen=float(kept.double().sum()),
                       oracle=float(best.double().sum()),exact=int((kept==best).sum()),
                       late=int((d[r,chosen]>2.).sum()),decisive=int(decisive.sum()),correct=float(correct))
            if name=='aligned':
                row.update(relative=float((pred/a-1.).abs().double().sum()),
                           delay=float((t-d).abs().double().sum()),
                           allocation=float(((parts-classes).abs().sum(2)/a).double().sum()))
    for name,row in stats.items():
        row.update(mean_regret=row['regret']/row['roots'],accuracy=row['correct']/max(1,row['decisive']))
        if name=='aligned':
            row.update(area_mape=row['relative']/row['graphs'],delay_mae=row['delay']/row['graphs'],
                       class_error=row['allocation']/row['graphs'])
    return dict(stats)

def train(args,streams,stamp,stats,loading,seed,mode):
    torch.manual_seed(seed)
    start=time.process_time();w=time.monotonic()
    cfg=dict(mode=mode,width=args.width)
    net=Price(**cfg)
    net.calibrate(torch.cat([g[0].flatten(0,1) for g in streams['fit'].values()]))
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.016,foreach=False)
    meta=dict(kind=KIND,config=cfg,features=signature(),training=sha(Path(__file__).read_bytes()),
              seed=seed,stop=args.stop,batch=args.batch,epochs=args.epochs,lr=args.lr,
              manifest=stamp,parameters=sum(p.numel() for p in net.parameters()))
    dest=args.out/(mode+'-'+str(seed))
    dest.mkdir(parents=True,exist_ok=True)
    report=dest/'report.json';file=dest/'state.pt'
    if report.exists():
        old=json.loads(report.read_text())
        if old['metadata']!=meta:raise ValueError('run changed')
        return True
    hist=[];best=math.inf;prev=[0.,0.]
    if file.is_file():
        state=torch.load(file,weights_only=True,map_location='cpu')
        if state['metadata']!=meta:raise ValueError('checkpoint mismatch')
        net.load_state_dict(state['net']);opt.load_state_dict(state['opt'])
        hist=state['history'];prev=state['elapsed'];best=state['best']
        print('recovered',mode,seed,len(hist),flush=True)
    else:store(dest/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
    def elapsed():return [prev[0]+time.process_time()-start,prev[1]+time.monotonic()-w]
    for epoch in range(len(hist),args.epochs):
        for entry in opt.param_groups:
            entry['lr']=args.lr*(.55+.45*math.cos(epoch*math.pi/args.epochs))
        total=0.;n=0
        net.train()
        for batch in batches(streams['fit'],args.batch,seed*121+epoch):
            opt.zero_grad(set_to_none=True)
            error=loss(net,batch)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=len(batch[0])*float(error.detach());n+=len(batch[0])
        dev=evaluate(net,streams['dev'])['aligned']
        score=dev['mean_regret']+.12*dev['area_mape']+.023*dev['delay_mae']
        if score<best:
            best=score
            store(dest/'best.safetensors',net.state_dict(),dict(meta,epoch=epoch+1))
        hist.append(dict(epoch=epoch+1,loss=total/n,dev_regret=dev['mean_regret'],selection=score))
        tmp=file.with_suffix('.writing')
        torch.save(dict(metadata=meta,net=net.state_dict(),opt=opt.state_dict(),history=hist,
                        elapsed=elapsed(),best=best),tmp)
        tmp.replace(file)
        if (epoch+1)%10==0:print(seed,mode,epoch+1,round(score,6),list(map(round,elapsed())),flush=True)
        if args.until==epoch+1:return False
    store(dest/'final.safetensors',net.state_dict(),dict(meta,epoch=args.epochs))
    best,params=read(dest/'best.safetensors')
    net.load_state_dict(params)
    mixed=evaluate(net,streams['mixed'])
    int8=evaluate(quantize_model(net),streams['mixed'])
    row=dict(metadata=meta,chosen=best['epoch'],counts=stats,history=hist,dev=evaluate(net,streams['dev']),
             mixed=mixed,int8=int8,cpu_wall=elapsed(),loading=loading,gpu_seconds=0,
             peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tmp=report.with_suffix('.pending')
    tmp.write_text(json.dumps(row,sort_keys=True,allow_nan=False,indent=2)+'\n')
    tmp.replace(report)
    print('mixed',mode,seed,[(k,round(v['mean_regret'],6)) for k,v in mixed.items()],flush=True)
    return True

def run(args):
    torch.set_num_threads(1)
    stamp,stats,streams,seconds=dataset(args)
    print('loaded',stamp,dict(stats),seconds,flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            if not train(args,streams,stamp,stats,seconds,seed,mode):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[416,637,928])
    p.add_argument('--modes',nargs='+',default=['joint','collapsed','private','regression','shuffle'])
    for k,v in dict(stop=1200,batch=32,width=64,epochs=30,until=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.0018)
    run(p.parse_args())
