"""Censored likelihood on visited beam states and optimal move sets."""
from repair import Net,KIND,signature,observed,torch,nn,sha,Path,read,quantize_model,policy_scores
from visit_cache import decode,digest,code,sqlite3,json,time,Counter,defaultdict,shutil
from train_operand import memory,host_bytes,schedule,save_state
from package import store
from rollout import write
from mismatch import guess,PURE
import argparse,math

def prepare(args):
    with sqlite3.connect(f'file:{args.data}?mode=ro',uri=True,timeout=90) as db:
        v,conf=db.execute('select * from meta').fetchone()
        setup=json.loads(conf)
        if v!=code():raise ValueError('feature cache')
        finished=dict(db.execute('select * from complete'))
        if not args.preview and set(finished)!={'fit','mixed','dev'}:raise ValueError('incomplete splits')
        groups={};stats={};stamp=[]
        for fold in ('fit','dev') if args.preview else ('fit','dev','mixed'):
            rows=defaultdict(list)
            limit=args.preview if fold=='fit' else args.dev_preview
            if not limit:limit=setup['training'][fold]
            if not args.preview and limit!=setup['training'][fold]:raise ValueError('incomplete release fold')
            stride=setup['training']['batch']
            prefixes=[x[0] for x in db.execute('select lo from progress where fold=? and lo<? order by lo',(fold,limit))]
            if prefixes!=list(range(0,limit,stride)):raise ValueError('partial batch range')
            totals=Counter()
            for lo,n,j,b,k,buf in db.execute('select lo,n,j,b,key,data from blocks where fold=? and lo<? order by lo,n,j',(fold,limit)):
                if digest(buf)!=k:raise ArithmeticError('integrity')
                stamp.append((fold,lo,n,j,k))
                x,a,y=decode(n,b,buf)
                rows[n].append((x,a,y))
                totals.update(states=b,actions=a.numel(),tokens=2*n*b,roots=int(y[:,2].sum()),
                              two=int((y[:,0]==2).sum()),three=int((y[:,0]==3).sum()))
            groups[fold]={}
            for n,parts in sorted(rows.items()):
                x,a,y=map(torch.cat,zip(*parts))
                groups[fold][n]=(x,(a,y))
                parts.clear()
            stats[fold]=totals
            if not totals['states']:raise ValueError('empty fold')
    return groups,dict(source=v,setup=setup,manifest=digest(repr(stamp).encode()),stats=stats,
                    preview=args.preview,dev_preview=args.dev_preview)

def target(a):
    best=a.amin(1,keepdim=True)
    return (a==best)&(a<255)

def objective(model,x,a,y,stride,coverage):
    logits,mass,experts=model(x)
    chosen=target(a)
    positive=(y[:,0]>=2)
    eligible=(y[:,0].long()-2).clamp(0,1)
    conditional=experts.gather(2,eligible[:,None,None].expand(-1,a.shape[1],1)).squeeze(-1)
    # Sampled unresolved states stand in for stride distinct observations.
    # The gate sees that an answer may need more than the tested depth.
    scaling=torch.where(positive,1.,float(stride))
    nll=-observed(mass,y)
    gate=(scaling*nll).sum()/scaling.sum()
    if not positive.any():return gate
    def labels(scores):
        s=scores[positive];good=chosen[positive]
        hit=s.masked_fill(~good,-1.e4).logsumexp(1)
        mean=(s*good).sum(1)/good.sum(1)
        return -((1.-coverage)*hit+coverage*mean).mean()
    supervised=labels(conditional)
    if model.method=='direct':return supervised+.25*gate
    return .62*supervised+.38*labels(logits)+.7*gate

def outcome(logits,a,y):
    total=Counter(n=len(logits))
    selected=target(a)
    known=selected.any(1)
    rank=selected.gather(1,logits.argmax(1)[:,None]).flatten()
    loss=-logits.masked_fill(~selected,-1.e4).logsumexp(1)
    for tag,keep in [('all',known),('root',y[:,2].bool()&known),('step',(y[:,2]==0)&known),
                     ('two',y[:,0]==2),('three',y[:,0]==3)]:
        total[tag+'_n']=int(keep.sum())
        total[tag+'_hit']=int((rank&keep).sum())
        total[tag+'_nll']=float(loss[keep].double().sum())
    return total

@torch.inference_mode()
def assess(model,blocks,batch,mode='normal'):
    totals=Counter()
    if model is not None:model.eval()
    for n,ix in schedule(blocks,batch):
        x,(a,y)=blocks[n]
        data=x[ix].float()
        if model is None:
            logits=policy_scores(data)
            if mode in ('rule','both'):
                v=torch.from_numpy(guess(data[:,:,len(PURE):-1].numpy()))
                logits=(v if mode=='rule' else v+logits).log_softmax(1)
        else:
            logits,q,_=model(data,mode=='hide')
            totals.update(censored_nll=float(-observed(q,y[ix]).double().sum()),
                          predicts_two=int((q.argmax(1)==0).sum()))
        totals.update(outcome(logits,a[ix],y[ix]))
    if not totals['all_n']:raise ValueError('absent oracle data')
    return dict(totals,loss=totals['all_nll']/totals['all_n'],accuracy=totals['all_hit']/totals['all_n'])

def train(args,data,meta,load,seed,method,dest):
    torch.manual_seed(seed)
    cfg=dict(width=args.width,method=method)
    fitset={}
    for n,(x,(a,y)) in data['fit'].items():
        if method in ('origin','branch'):
            keep=y[:,2].bool() if method=='origin' else y[:,2]==0
            if keep.any():fitset[n]=(x[keep],(a[keep],y[keep]))
        else:fitset[n]=(x,(a,y))
    tokens=sum(2*n*len(x) for n,(x,_) in fitset.items())
    actions=sum(a.numel() for x,(a,y) in fitset.values())
    if tokens<=0:raise ValueError('no training states')
    net=Net(**cfg)
    sample=torch.cat([x.reshape(-1,x.shape[-1])[::37] for x,_ in fitset.values()])
    net.normalize(sample)
    del sample
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01,betas=(.9,.98),foreach=False)
    dest.mkdir(exist_ok=True,parents=True)
    identity=dict(kind=KIND,config=cfg,seed=seed,epochs=args.epochs,lr=args.lr,coverage=args.coverage,
                  features=signature(),batch=args.batch,source=meta['setup']['base'],manifest=meta['manifest'],
                  training=sha(Path(__file__)),parameters=sum(p.numel() for p in net.parameters()))
    recovery=dest/'step.pt'
    elapsed=[0.,0.];best=None;track=[]
    epoch=pos=step=0
    if recovery.exists():
        ck=torch.load(recovery,map_location='cpu',weights_only=True)
        if ck['identity']!=identity:raise ValueError('resume contract')
        net.load_state_dict(ck['state'])
        opt.load_state_dict(ck['opt'])
        epoch,pos,step=ck['cursor'];best=ck['best'];track=ck['track'];elapsed=ck['elapsed']
        print('resumed',method,seed,step,flush=True)
    else:store(dest/'initial.safetensors',net.state_dict(),dict(identity,epoch=0))
    t=time.process_time();w=time.monotonic()
    def times():return [elapsed[0]+time.process_time()-t,elapsed[1]+time.monotonic()-w]
    def checkpoint():
        save_state(recovery,dict(identity=identity,state=net.state_dict(),opt=opt.state_dict(),
                   cursor=(epoch,pos,step),best=best,track=track,elapsed=times()))
    while epoch<args.epochs:
        order=schedule(fitset,args.batch,epoch+seed*311)
        net.train()
        for n,ix in order[pos:]:
            x,(a,y)=fitset[n]
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=args.lr*(.09+.91*math.cos(math.pi*step/(2*len(order)*args.epochs))**2)
            loss=objective(net,x[ix],a[ix],y[ix],meta['setup']['stride'],args.coverage)
            if not torch.isfinite(loss):raise ArithmeticError('training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step+=1;pos+=1
            if step==args.until or step%args.every==0:
                checkpoint()
                if step==args.until:return False
        epoch+=1;pos=0
        store(dest/'final.safetensors',net.state_dict(),dict(identity,epoch=epoch))
        dev=assess(net,data['dev'],args.batch)
        score=(dev['loss'],-dev['all_hit'])
        if best is None or score<best:
            best=score
            store(dest/'best.safetensors',net.state_dict(),dict(identity,epoch=epoch))
        track.append(dict(epoch=epoch,dev=dev,step=step,cpu_wall=times()))
        checkpoint()
        print(method,seed,epoch,step,dev['all_hit'],round(dev['loss'],5),list(map(round,times())),flush=True)
    item,state=read(dest/'best.safetensors')
    net.load_state_dict(state)
    fold='dev' if args.preview else 'mixed'
    results={label:assess(m,data[fold],args.batch,label) for m,label in [
        (net,'normal'),(net,'hide'),(quantize_model(net),'int8'),(None,'base'),(None,'rule'),(None,'both')]}
    seconds=times()
    report=dict(meta=item,history=track,heldout=results,fold=fold,cache=meta,load=load,
                cpu_wall=seconds,tokens=tokens*epoch,actions=actions*epoch,tokens_per_second=tokens*epoch/seconds[1],
                peak_kib=memory(),gpu_seconds=0)
    write(dest/'report.json',report)
    print('test',fold,method,seed,{k:v['all_hit'] for k,v in results.items()},flush=True)
    return True

def run(args):
    torch.set_num_threads(1)
    if min(args.every,args.batch,args.epochs,args.lr)<=0 or not 0<=args.coverage<=1:raise ValueError('setup')
    args.out.mkdir(exist_ok=True,parents=True)
    if host_bytes()<(4<<30) or shutil.disk_usage(args.out).free<1<<28:raise MemoryError('capacity')
    t=time.process_time();w=time.monotonic()
    data,info=prepare(args)
    load=[time.process_time()-t,time.monotonic()-w]
    print('loaded',info['manifest'],info['stats'],load,memory(),flush=True)
    for seed in args.seeds:
        for method in args.methods:
            d=args.out/f'{method}-{seed}'
            if (d/'report.json').exists():
                saved=json.loads((d/'report.json').read_text())
                if saved['cache']!=info or saved['meta']['training']!=sha(Path(__file__)):
                    raise ValueError('stale report')
                continue
            if not train(args,data,info,load,seed,method,d):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','out'):p.add_argument(name,type=Path)
    for k,v in dict(width=48,epochs=6,batch=128,every=160,until=0,preview=0,dev_preview=0).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--coverage',type=float,default=.18)
    p.add_argument('--methods',nargs='+',default=['reach','direct','prior','alone','origin'])
    p.add_argument('--seeds',nargs='+',type=int,default=[337,531,760])
    run(p.parse_args())
