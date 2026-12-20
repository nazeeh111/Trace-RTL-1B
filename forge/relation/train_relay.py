"""Fit one signed-incidence residual to all paths of the frozen transformer."""
from relay import (KIND,signature,Relay,observed,WIDTH,torch,nn,read,quantize_model,CHANNELS,sha,Path,Counter)
from latent_cache import version,unpack
from ensemble_cache import decode,stamp,code,sqlite3,json,shutil,np,zlib,defaultdict,time,digest
from train_repair import target,schedule,store,save_state,write,host_bytes,memory,outcome
import argparse,math

def data(args):
    def connect(f):return sqlite3.connect(f'file:{f}?mode=ro',uri=True,timeout=90)
    source,scores,latent=map(connect,(args.data,args.predictions,args.hidden))
    k,conf=source.execute('select * from meta').fetchone()
    a,b,c=scores.execute('select * from meta').fetchone()
    d,e,f=latent.execute('select * from meta').fetchone()
    if not (k==code() and a==stamp() and d==version() and conf==b==e and c==f):
        raise ValueError('cache provenance')
    config=json.loads(conf)
    sets={};totals={};manifest=[]
    for fold in (('fit','dev') if args.preview else ('fit','dev','mixed')):
        step=config['training']['batch']
        limit=args.preview if args.preview and fold=='fit' else config['training'][fold]
        if not args.preview:
            tag=source.execute('select keys from complete where fold=?',(fold,)).fetchone()
            if tag is None or any(db.execute('select src from complete where fold=?',(fold,)).fetchone()!=tag
                                  for db in (scores,latent)):raise ValueError('incomplete source')
        groups={};total=Counter()
        sizes=list(source.execute('select n,sum(b) from blocks where fold=? and lo<? group by n order by n',(fold,limit)))
        for n,size in sizes:
            actions=5*n*(n-1)//2
            groups[n]=(torch.empty((size,actions,WIDTH+3),dtype=torch.float16),
                (torch.empty((size,2*n,2,CHANNELS),dtype=torch.int8),torch.empty((size,2*n,2,1)),
                 torch.empty((size,actions),dtype=torch.uint8),torch.empty((size,3),dtype=torch.int8)))
        cursor=Counter()
        for lo in range(0,limit,step):
            rows=source.execute('select n,j,b,key,data from blocks where fold=? and lo=? order by n,j',(fold,lo))
            count=0
            for n,j,m,key,block in rows:
                count+=1
                if digest(block)!=key:raise ArithmeticError('digest')
                buf=[]
                for db,table in ((scores,'preds'),(latent,'activations')):
                    extra=db.execute('select b,parent,key,buf from '+table+' where fold=? and lo=? and n=? and j=?',
                                     (fold,lo,n,j)).fetchone()
                    if not extra or extra[:2]!=(m,key) or digest(extra[3])!=extra[2]:raise ValueError('data mismatch')
                    manifest.append((fold,lo,n,j,key,extra[2]))
                    buf.append(extra[3])
                x,targets,labels=decode(n,m,block)
                log=torch.from_numpy(np.frombuffer(zlib.decompress(buf[0]),np.float16).copy()).view(m,-1,3)
                q,s=unpack(buf[1],m,n)
                if not torch.isfinite(s).all() or s.min()<=0:raise ValueError('scale')
                idx=slice(cursor[n],cursor[n]+m)
                arr,(codebook,scale,costs,goals)=groups[n]
                arr[idx]=torch.cat((x[...,:WIDTH],log),2)
                codebook[idx]=q;scale[idx]=s;costs[idx]=targets;goals[idx]=labels
                cursor[n]+=m
                total.update(states=m,actions=targets.numel(),tokens=m*n*2,known=int((labels[:,0]>=2).sum()))
            if not count:raise ValueError('missing batch')
        if cursor!=dict(sizes):raise ValueError('incomplete')
        sets[fold]=groups
        totals[fold]=dict(total)
    return sets,dict(manifest=digest(repr(manifest).encode()),totals=totals,preview=args.preview,
                     sources=json.loads(c),stride=config['stride'])

def batch(values,idx):
    x,(q,s,c,y)=values
    return x[idx],q[idx].float()*s[idx],c[idx],y[idx]

def loss(model,n,values,stride):
    x,h,a,y=values
    logits,mass,conditional,_=model(n,x,h)
    known=y[:,0]>=2
    scale=torch.where(known,1.,float(stride))
    cost=-(observed(mass,y)*scale).sum()/scale.sum()
    if not known.any():return cost
    win=target(a)[known]
    def act(p):
        broad=-(p*win).sum(1)/win.sum(1)
        marginal=-p.masked_fill(~win,-1.e4).logsumexp(1)
        return (.73*marginal+.27*broad).mean()
    index=(y[known,0]-2).long()
    prefix=conditional[known].gather(2,index[:,None,None].expand(-1,a.size(1),1)).squeeze(2)
    return .55*cost+.68*act(prefix)+.32*act(logits[known])

@torch.inference_mode()
def assess(model,blocks,size,mode=''):
    total=Counter()
    model.eval()
    for n,idx in schedule(blocks,size):
        x,h,a,y=batch(blocks[n],idx)
        if mode in ('base','compact','sparse'):
            col=['base','compact','sparse'].index(mode)
            logits=x[...,WIDTH+col].float().log_softmax(1)
        else:
            logits,mass,_,gate=model(n,x,h,mode)
            total.update(censored=float(-observed(mass,y).sum()))
            for j,key in enumerate(('base','compact','sparse')):
                total.update({key:float(gate[:,j].exp().sum())})
        total.update(outcome(logits,a,y))
    return dict(total,loss=total['all_nll']/total['all_n'],accuracy=total['all_hit']/total['all_n'])


def fit(out,args,sets,meta,loaded,seed,method):
    torch.manual_seed(seed)
    train=sets['fit']
    cfg=dict(width=args.width,method=method)
    model=Relay(**cfg)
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
            phase=count/(args.epochs*len(order))
            opt.param_groups[0]['lr']=args.lr*(.10+.9*math.cos(phase*math.pi/2.)**2)
            opt.zero_grad(set_to_none=True)
            loss(model,n,batch(train[n],idx),meta['stride']).backward()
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
                   ('','base','compact','sparse','erase','off','hide')}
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
    for name in ('data','predictions','hidden','out'):p.add_argument(name,type=Path)
    for k,v in dict(width=20,epochs=5,preview=0,batch=128,until=0,every=128).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--methods',nargs='+',default=['delta','shared','pure','output','hide'])
    p.add_argument('--seeds',type=int,nargs='+',default=[317,603,997])
    run(p.parse_args())
