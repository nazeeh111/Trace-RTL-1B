"""Learn gates from simultaneous interventions, with optional cheaper completions."""
import argparse,math,time,resource,hashlib,json,random,sqlite3
from pathlib import Path
from collections import Counter,defaultdict
from specification import step,close,Solution
from corpus import read,version,identity
from network_joint import Joint,encode,signature,store,torch,quantize_model
from package import read as weights

def snapshot(path,stop):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        stamp=db.execute('select code from meta').fetchone()[0]
        if stamp!=version():raise ValueError('source code mismatch')
        if db.execute('select max(seed) from seen').fetchone()[0]<stop:raise ValueError('pending extraction')
        rows=db.execute('select id,seed,kind,fold,body from examples where seed<? order by seed,id',(stop,)).fetchall()
    return rows

def trace(task,answer):
    x=task.inputs
    for t,(i,j,k) in enumerate(answer.gates[:-1]):
        # Any live remaining gate is a correct next choice. Include them
        # all. Termination can address either port in either polarity.
        if close(x,task) is not None:break
        n=len(x)
        opts=[(u*n+v)*5+op for u,v,op in answer.gates[t:] if v<n]
        if not opts:raise ValueError('teacher without a move')
        yield x,opts
        x=x+(step(i,j,k,x,task.mask),)

def examples(args):
    start=time.process_time();w=time.monotonic()
    stats=Counter()
    sha=hashlib.sha256()
    data=defaultdict(list)
    better={}
    if args.replay:
        with sqlite3.connect(f'file:{args.replay}?mode=ro',uri=True) as db:
            better={i:g for i,g in db.execute('select id,answer from replay where answer is not null and seed<?',(args.stop,))}
    for key,seed,kind,fold,body in snapshot(args.source,args.stop):
        if fold=='mixed' or fold=='dev' and stats[fold]>=args.minimum:continue
        p,a=read(body)
        if identity(p)!=key or kind in ('mix','blend'):raise ValueError('cross split')
        if fold=='fit' and key in better:
            gates,roots=json.loads(better[key])
            new=Solution(tuple(map(tuple,gates)),tuple(roots)).verify(p)
            if new.charge()<a.charge():
                stats['improved']+=1
                a=new
        sha.update(str((key,a)).encode())
        stats[fold]+=1
        stats[fold+'_joint']+=int(not p.cartesian())
        for x,opts in trace(p,a):
            data[fold,len(x)].append((x,p,opts))
            stats[fold+'_states']+=1
    if not stats['fit_states'] or not stats['dev_states']:raise ValueError('training sample')
    digest=sha.hexdigest()
    print('rows',dict(stats),digest,flush=True)
    result=defaultdict(list)
    for (fold,n),rows in sorted(data.items()):
        for start_at in range(0,len(rows),args.batch):
            part=rows[start_at:start_at+args.batch]
            target=torch.zeros(len(part),5*n*n,dtype=torch.bool)
            for i,(x,p,a) in enumerate(part):target[i,a]=True
            feats=encode([(x,p) for x,p,a in part]).half()
            result[fold].append((feats,target))
    print('prepared',round(time.process_time()-start,3),round(time.monotonic()-w,3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    return result,dict(stats),digest

def loss(net,features,mask):
    z=net(features.float())
    nll=torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(~mask,-1.e4),1)
    flat=z.detach()
    good=mask.gather(1,flat.topk(5).indices)
    return nll.mean(),torch.stack((nll.detach(),good[:,0],good.any(1)),-1).sum(0)

def avg(metrics,n):
    return [round(float(z/n),6) for z in metrics]
@torch.no_grad()
def evaluate(net,batches):
    net.eval()
    return avg(sum(loss(net,x,y)[1] for x,y in batches),sum(len(x) for x,y in batches))

def train(args):
    torch.set_num_threads(args.threads)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    batches,stats,digest=examples(args)
    for mode in args.modes:
        for seed in args.seeds:
            d=out/f'{mode}-{seed}';d.mkdir(exist_ok=True)
            torch.manual_seed(seed)
            cfg=dict(h=args.width,layers=args.layers,tri=args.triad,d=args.axes,mode=mode)
            net=Joint(**cfg)
            controls={k:getattr(args,k) for k in ['batch','epochs','stop','minimum','lr','threads']}
            meta=dict(kind='pair-rel-v1',config=cfg,control=controls,seed=seed,manifest=digest,code=signature(),
                      parameters=sum(v.numel() for v in net.parameters()))
            if args.init:
                base,w=weights(args.init)
                if base['code']!=signature() or base['config']!=cfg:raise ValueError('initial model')
                net.load_state_dict(w)
                meta['init']=hashlib.sha256(args.init.read_bytes()).hexdigest()
            opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.02)
            path=d/'resume.pt'
            prior=[0.,0.];hist=[];epoch=updates=0;best=math.inf
            if path.is_file():
                old=torch.load(path,weights_only=True,map_location='cpu')
                if meta!=old['meta']:raise ValueError('training configuration changed')
                net.load_state_dict(old['weights'])
                opt.load_state_dict(old['opt'])
                prior=old['duration'];epoch=old['epoch'];best=old['best'];hist=old['history']
                updates=old['updates']
                print(mode,'resume',epoch,flush=True)
            else:store(d/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
            t=time.process_time();w=time.monotonic()
            if not epoch:
                hist.append(dict(epoch=0,dev=evaluate(net,batches['dev'])))
                print(mode,meta['parameters'],hist[-1],flush=True)
            while epoch<min(args.until or args.epochs,args.epochs):
                lr=args.lr*(.06+.94*math.cos(math.pi*epoch/(2*args.epochs))**2)
                for group in opt.param_groups:group['lr']=lr
                order=list(range(len(batches['fit'])))
                random.Random(3791*seed+epoch).shuffle(order)
                net.train()
                metrics=torch.zeros(3)
                for i in order:
                    x,target=batches['fit'][i]
                    opt.zero_grad(set_to_none=True)
                    l,obs=loss(net,x,target)
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    metrics+=obs
                    updates+=1
                epoch+=1
                dev=evaluate(net,batches['dev'])
                elapsed=[prior[0]+time.process_time()-t,prior[1]+time.monotonic()-w]
                row=dict(epoch=epoch,updates=updates,fit=avg(metrics,stats['fit_states']),dev=dev,
                         cpu=round(elapsed[0],3),wall=round(elapsed[1],3),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                print(mode,seed,json.dumps(row),flush=True)
                hist.append(row)
                if dev[0]<best:
                    best=dev[0]
                    store(d/'best.safetensors',net.state_dict(),dict(meta,epoch=epoch))
                tmp=d/'temp.pt'
                torch.save(dict(meta=meta,weights=net.state_dict(),opt=opt.state_dict(),duration=elapsed,epoch=epoch,
                                updates=updates,history=hist,best=best),tmp)
                tmp.replace(path)
                (d/'train.json').write_text(json.dumps(dict(meta=meta,stats=stats,history=hist),indent=2)+'\n')
            if epoch==args.epochs:
                store(d/'final.safetensors',net.state_dict(),dict(meta,epoch=epoch))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--modes',nargs='+',default=['joint','separate','linear','raw'])
    p.add_argument('--seeds',type=int,nargs='+',default=[601])
    p.add_argument('--replay',type=Path)
    p.add_argument('--init',type=Path)
    p.add_argument('--triad',action='store_true')
    for key,v in dict(width=48,layers=3,axes=16,threads=1,batch=96,stop=60,epochs=12,until=0,minimum=1400).items():
        p.add_argument('--'+key,type=int,default=v)
    p.add_argument('--lr',type=float,default=.002)
    train(p.parse_args())
