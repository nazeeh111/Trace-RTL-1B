"""Compare short exact suffixes with witness supervision on identical rows."""
from triangle import (torch,nn,Adjustment,KIND,signature,sha,read,Path,np)
from collect_suffix import version,digest,sqlite3,defaultdict,Counter
from train_operand import schedule,save_state,memory,host_bytes
from bank import unpack
from operand import Policy as Base,Empty
from package import store,quantize_model
from rollout import write
import argparse,time,math,json,shutil

def load(args):
    teacher=Base(args.base)
    if not isinstance(teacher.decoder,Empty):raise ValueError('needs scratch pretraining')
    with sqlite3.connect(f'file:{args.data}?mode=ro',uri=True) as db:
        cfg,settings=db.execute('select * from settings').fetchone()
        splits=dict(db.execute('select fold,source from splits'))
        if cfg!=version() or set(splits)!={'dev','fit','mixed'}:raise ValueError('incomplete dataset')
        keys=[];data={};summary={}
        for label in ('fit','dev','mixed'):
            records=defaultdict(list)
            parts=db.execute('select i,n,key,data from groups where fold=? order by i,n',(label,))
            for i,n,key,raw in parts:
                if digest(raw)!=key:raise ValueError('example integrity')
                keys.append((label,i,n,key))
                x,y=unpack(raw)
                actions=n*(n-1)*5//2
                a=torch.from_numpy(x.copy()).reshape(-1,actions,53)
                b=torch.from_numpy(y.copy()).reshape(-1,actions)
                if not all((b&bit).any(1).all() for bit in [1,2,4]):raise ValueError('missing actions')
                records[n].append((a,b))
            data[label]={}
            counts=Counter()
            with torch.no_grad():
                for n,items in sorted(records.items()):
                    x,y=map(torch.cat,zip(*items))
                    z=torch.cat([teacher.net(part,n) for part in x.split(args.batch)])
                    if not z.isfinite().all():raise ArithmeticError('base')
                    data[label][n]=(x,(y,z))
                    counts.update(states=len(x),tokens=len(x)*n*2,actions=y.numel())
            summary[label]=counts
    return data,dict(code=cfg,parameters=json.loads(settings),splits=splits,
                manifest=digest(repr(keys).encode()),rows=summary)

def report(scores,y):
    top=scores.argmax(1)
    best=(y&2).bool()
    z=y.gather(1,top[:,None]).flatten()
    lp=scores.log_softmax(1)
    hits=best.gather(1,scores.topk(min(5,scores.shape[1]),1).indices).any(1)
    return Counter(n=len(y),nll=round(float(-lp.masked_fill(~best,-1.e5).logsumexp(1).double().sum()),9),
                  cheap=int((z&2).bool().sum()),short=int((z&4).bool().sum()),teacher=int((z&1).bool().sum()),
                  top5=int(hits.sum()))

@torch.no_grad()
def validate(model,groups,batch,mask=False):
    counts=Counter()
    if model is not None:model.eval()
    for n,idx in schedule(groups,batch):
        x,(y,z)=groups[n]
        score=z[idx] if model is None else model(x[idx],z[idx],n,mask)
        counts.update(report(score,y[idx]))
    n=counts['n']
    return dict(counts,loss=counts['nll']/n,top1=counts['cheap']/n)

def fit(args,folder,groups,data,seed,mode,loading):
    label={'witness':1,'exact':2,'short':4,'local':2}[mode]
    cfg=dict(context=mode!='local',hidden=args.hidden,width=args.width)
    torch.manual_seed(seed)
    model=Adjustment(**cfg)
    sample=torch.cat([x.reshape(-1,53)[::11] for x,_ in groups['fit'].values()])
    model.calibrate(sample)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.02,betas=(.9,.98),foreach=False)
    folder.mkdir(exist_ok=True,parents=True)
    info=dict(kind=KIND,config=cfg,source=sha(args.base),manifest=data['manifest'],mode=mode,seed=seed,
              epochs=args.epochs,batch=args.batch,lr=args.lr,reg=args.reg,training=sha(Path(__file__)),
              code=signature(),parameters=sum(p.numel() for p in model.parameters()))
    resume=folder/'recovery.pt'
    it=epoch=cursor=0;track=[];prior=[0.,0.];best=None
    t=time.process_time();w=time.monotonic()
    if resume.exists():
        b=torch.load(resume,map_location='cpu',weights_only=True)
        if b['meta']!=info:raise ValueError('training configuration changed')
        model.load_state_dict(b['model']);optimizer.load_state_dict(b['opt'])
        it=b['it'];epoch=b['epoch'];cursor=b['cursor'];track=b['track'];prior=b['times'];best=b['best']
        print('recovered',mode,seed,epoch,it,flush=True)
    else:
        store(folder/'initial.safetensors',model.state_dict(),dict(info,epoch=0))
    def elapsed():return [prior[0]+time.process_time()-t,prior[1]+time.monotonic()-w]
    def checkpoint():
        save_state(resume,dict(meta=info,model=model.state_dict(),opt=optimizer.state_dict(),
               it=it,epoch=epoch,cursor=cursor,track=track,times=elapsed(),best=best))
    while epoch<args.epochs:
        fitset=groups['fit']
        order=schedule(fitset,args.batch,seed*9923+epoch)
        updates=args.epochs*len(order)
        model.train()
        for n,ix in order[cursor:]:
            x,(y,z)=fitset[n]
            correct=(y[ix]&label).bool()
            step=args.lr*(.56+.44*math.cos(math.pi*it/updates))*min(1.,(it+1)/24.)
            optimizer.param_groups[0]['lr']=step
            optimizer.zero_grad(set_to_none=True)
            base=z[ix]
            out=model(x[ix],base,n)
            lp=out.log_softmax(1)
            # Maximize total probability of the permitted set. A KL penalty
            # limits damage when the near-terminal distribution shifts.
            mass=lp.masked_fill(~correct,-1.e4).logsumexp(1)
            kl=(base.softmax(1)*(base.log_softmax(1)-lp)).sum(1)
            loss=(-mass+args.reg*kl).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();it+=1;cursor+=1
            if it%args.every==0 or it==args.until:
                checkpoint()
                if it==args.until:return False
        epoch+=1;cursor=0
        store(folder/'final.safetensors',model.state_dict(),dict(info,epoch=epoch))
        dev=validate(model,groups['dev'],args.batch)
        score=(-dev['cheap'],dev['loss'])
        if best is None or score<best:
            best=score
            store(folder/'best.safetensors',model.state_dict(),dict(info,epoch=epoch))
        track.append(dict(epoch=epoch,updates=it,dev=dev,times=elapsed()))
        checkpoint()
        print(seed,mode,epoch,dev['cheap'],round(dev['loss'],5),list(map(round,elapsed())),flush=True)
    meta,p=read(folder/'best.safetensors')
    model.load_state_dict(p)
    results=dict(selected=validate(model,groups['mixed'],args.batch),
                 base=validate(None,groups['mixed'],args.batch),
                 mask=validate(model,groups['mixed'],args.batch,True),
                 quant=validate(quantize_model(model),groups['mixed'],args.batch))
    total=data['rows']['fit']['tokens']*args.epochs
    seconds=elapsed()
    write(folder/'report.json',dict(meta=meta,history=track,mixed=results,data=data,
                cpu_wall=seconds,loading=loading,tokens=total,tokens_per_second=total/seconds[1],
                peak_kib=memory(),gpu_seconds=0))
    print('transfer',seed,mode,{k:v['cheap'] for k,v in results.items()},flush=True)
    return True

def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    if min(args.epochs,args.batch,args.every)<1:raise ValueError('training budget')
    if host_bytes()<1<<30 or shutil.disk_usage(args.out).free<1<<28:raise MemoryError('capacity')
    t=time.process_time();w=time.monotonic()
    data,meta=load(args)
    loading=[time.process_time()-t,time.monotonic()-w]
    print('loaded',meta['rows'],loading,flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            folder=args.out/(mode+'-'+str(seed))
            if (folder/'report.json').exists():
                current=json.loads((folder/'report.json').read_text())['meta']
                expected=dict(manifest=meta['manifest'],source=sha(args.base),seed=seed,mode=mode,
                              training=sha(Path(__file__)),code=signature(),lr=args.lr,reg=args.reg,
                              batch=args.batch,epochs=args.epochs,
                              config=dict(context=mode!='local',hidden=args.hidden,width=args.width))
                if any(current[k]!=v for k,v in expected.items()):raise ValueError('stale fit')
                continue
            if not fit(args,folder,data,meta,seed,mode,loading):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','base','out'):p.add_argument(key,type=Path)
    for k,v in dict(epochs=8,hidden=32,width=8,batch=128,every=200,until=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--reg',type=float,default=.08)
    p.add_argument('--seeds',type=int,nargs='+',default=[137,542,920])
    p.add_argument('--modes',nargs='+',default=['exact','witness','local','short'])
    run(p.parse_args())
