"""Train set-equivariant, censored corrections on frozen policy logits."""
from arbitrate import (KIND,signature,observed,Arbiter,WIDTH,torch,nn,read,quantize_model,
                       Path,digest,sha,Counter)
from ensemble_cache import decode,stamp,code,sqlite3,json,shutil,np,zlib,defaultdict,time
from train_repair import (target,schedule,store,save_state,write,host_bytes,memory,outcome)
import argparse,math

def data(args):
    base=sqlite3.connect(f'file:{args.data}?mode=ro',uri=True,timeout=90)
    scores=sqlite3.connect(f'file:{args.predictions}?mode=ro',uri=True,timeout=90)
    a,b=base.execute('select * from meta').fetchone()
    x,y,z=scores.execute('select * from meta').fetchone()
    if a!=code() or x!=stamp() or b!=y:raise ValueError('cache identity')
    config=json.loads(b)
    if not args.preview:
        seen=dict(base.execute('select * from complete'))
        if set(seen)!={'dev','fit','mixed'} or dict(scores.execute('select * from complete'))!=seen:
            raise ValueError('incomplete split')
    groups={};totals={};manifest=[]
    for fold in ('dev','fit') if args.preview else ('dev','fit','mixed'):
        nmax=args.preview if args.preview and fold=='fit' else config['training'][fold]
        prior=defaultdict(list)
        total=Counter()
        step=config['training']['batch']
        for lo in range(0,nmax,step):
            q='select n,j,b,key,data from blocks where fold=? and lo=? order by n,j'
            blocks=base.execute(q,(fold,lo)).fetchall()
            if not blocks:raise ValueError('empty block')
            for n,j,m,key,block in blocks:
                extra=scores.execute('select b,parent,key,buf from preds where fold=? and lo=? and n=? and j=?',
                                     (fold,lo,n,j)).fetchone()
                if not extra or extra[:2]!=(m,key) or digest(block)!=key or digest(extra[3])!=extra[2]:
                    raise ValueError('logits mismatch')
                manifest.append((fold,lo,n,j,key,extra[2]))
                features,costs,goals=decode(n,m,block)
                logits=torch.from_numpy(np.frombuffer(zlib.decompress(extra[3]),np.float16).copy()).view(m,costs.shape[1],3)
                obs=torch.cat((features[...,:WIDTH],logits),2)
                prior[n].append((obs,costs,goals))
                total.update(states=m,actions=costs.numel(),tokens=m*n*2,known=int((goals[:,0]>=2).sum()))
        groups[fold]={}
        for n,entries in prior.items():
            features,costs,goals=map(torch.cat,zip(*entries))
            groups[fold][n]=(features,(costs,goals))
            entries.clear()
        totals[fold]=total
    return groups,dict(manifest=digest(repr(manifest).encode()),totals=totals,preview=args.preview,
                       serving=x,sources=json.loads(z),stride=config['stride'])

def loss(model,x,costs,labels,stride):
    logits,mass,short,choice=model(x)
    known=labels[:,0]>=2
    scale=torch.where(known,1.,float(stride))
    value=-(observed(mass,labels)*scale).sum()/scale.sum()
    if not known.any():return value
    winners=target(costs)[known]
    def branch(lp):
        p=lp[known]
        coverage=-(p*winners).sum(1)/winners.sum(1)
        first=-p.masked_fill(~winners,-1.e4).logsumexp(1)
        return (.68*first+.32*coverage).mean()
    # Exact targets are sets. Penalizing all but one witness would
    # suppress alternative legal gates. No winner is imputed to a failure.
    return .55*value+.65*branch(short)+.35*branch(logits)

@torch.inference_mode()
def assess(model,blocks,size,mode=''):
    total=Counter()
    if model is not None:model.eval()
    for n,idx in schedule(blocks,size):
        x,(costs,labels)=blocks[n]
        obs=x[idx].float()
        if mode in ('base','compact','sparse'):
            col=['base','compact','sparse'].index(mode)
            logits=obs[...,WIDTH+col].log_softmax(1)
        else:
            logits,mass,_,gate=model(obs,mode)
            total.update(censored=float(-observed(mass,labels[idx]).sum()))
            for j,key in enumerate(('base','compact','sparse')):total.update({key:float(gate[:,j].exp().sum())})
        total.update(outcome(logits,costs[idx],labels[idx]))
    return dict(total,loss=total['all_nll']/total['all_n'],accuracy=total['all_hit']/total['all_n'])

def fit(out,args,sets,meta,loaded,seed,method):
    torch.manual_seed(seed)
    train=sets['fit']
    cfg=dict(width=args.width,method=method)
    model=Arbiter(**cfg)
    model.fit(torch.cat([x.flatten(0,1)[::41] for x,_ in train.values()]))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.015,betas=(.9,.98),foreach=False)
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(kind=KIND,sources=meta['sources'],seed=seed,config=cfg,corpus=meta['manifest'],
          epochs=args.epochs,lr=args.lr,batch=args.batch,features=signature(),training=sha(Path(__file__)),
          parameters=sum(p.numel() for p in model.parameters()))
    ckpt=out/'step.pt'
    epoch=pos=count=0;best=None;curve=[];prev=[0.,0.]
    if ckpt.exists():
        ck=torch.load(ckpt,map_location='cpu',weights_only=True)
        if ck['identity']!=identity:raise ValueError('recovery mismatch')
        model.load_state_dict(ck['weights']);opt.load_state_dict(ck['opt'])
        epoch,pos,count=ck['cursor'];prev=ck['elapsed'];best=ck['best'];curve=ck['curve']
        print('resumed',method,seed,epoch,pos,count,flush=True)
    else:store(out/'initial.safetensors',model.state_dict(),dict(identity,epoch=0))
    t=time.process_time();w=time.monotonic()
    def elapsed():return [prev[0]+time.process_time()-t,prev[1]+time.monotonic()-w]
    def save():
        save_state(ckpt,dict(identity=identity,weights=model.state_dict(),opt=opt.state_dict(),
                cursor=(epoch,pos,count),elapsed=elapsed(),best=best,curve=curve))
    while epoch<args.epochs:
        model.train()
        order=schedule(train,args.batch,seed*1531+epoch)
        for n,idx in order[pos:]:
            x,(a,y)=train[n]
            phase=count/(args.epochs*len(order))
            opt.param_groups[0]['lr']=args.lr*(.10+.9*math.cos(phase*math.pi/2.)**2)
            opt.zero_grad(set_to_none=True)
            loss(model,x[idx],a[idx],y[idx],meta['stride']).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();count+=1;pos+=1
            if count%args.every==0 or count==args.until:
                save()
                if count==args.until:return False
        epoch+=1;pos=0
        dev=assess(model,sets['dev'],args.batch)
        rank=dev['loss'],-dev['all_hit']
        if best is None or rank<best:
            best=rank
            store(out/'best.safetensors',model.state_dict(),dict(identity,epoch=epoch))
        store(out/'final.safetensors',model.state_dict(),dict(identity,epoch=epoch))
        curve.append(dict(epoch=epoch,steps=count,dev=dev,cpu_wall=elapsed()))
        save()
        print(method,seed,epoch,count,dev['all_hit'],round(rank[0],5),list(map(round,elapsed())),flush=True)
    selected,weights=read(out/'best.safetensors')
    model.load_state_dict(weights)
    fold='dev' if args.preview else 'mixed'
    results={(mode or 'full'):assess(model,sets[fold],args.batch,mode) for mode in
                   ('','base','compact','sparse','average','off','hide','only')}
    results['head_int8']=assess(quantize_model(model),sets[fold],args.batch)
    seconds=elapsed()
    tokens=meta['totals']['fit']['tokens']*epoch
    write(out/'report.json',dict(meta=selected,cache=meta,curve=curve,fold=fold,scores=results,
          loaded=loaded,cpu_wall=seconds,tokens=tokens,tokens_per_second=tokens/seconds[1],
          peak_kib=memory(),gpu_seconds=0))
    print('test',fold,method,seed,{k:v['all_hit'] for k,v in results.items()},flush=True)
    return True

def run(args):
    torch.set_num_threads(1)
    if min(args.batch,args.lr,args.every,args.epochs)<=0:raise ValueError('training setup')
    args.out.mkdir(parents=True,exist_ok=True)
    if host_bytes()<(3<<30) or shutil.disk_usage(args.out).free<1<<28:raise MemoryError('capacity')
    t=time.process_time();w=time.monotonic()
    sets,meta=data(args)
    loaded=[time.process_time()-t,time.monotonic()-w]
    print('loaded',meta['manifest'],meta['totals'],loaded,memory(),flush=True)
    for seed in args.seeds:
        for mode in args.methods:
            folder=args.out/f'{mode}-{seed}'
            path=folder/'report.json'
            if path.is_file():
                rec=json.loads(path.read_text())
                if (rec['cache']!=meta or rec['meta']['training']!=sha(Path(__file__)) or
                    rec['meta']['features']!=signature()):raise ValueError('existing weights')
                continue
            if not fit(folder,args,sets,meta,loaded,seed,mode):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','predictions','out'):p.add_argument(name,type=Path)
    for k,v in dict(width=24,epochs=5,preview=0,batch=128,until=0,every=128).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--methods',nargs='+',default=['full','nosparse','compact','sparse','blend','prior'])
    p.add_argument('--seeds',type=int,nargs='+',default=[191,511,783])
    run(p.parse_args())
