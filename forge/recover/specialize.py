"""Random-start mixed-trace training with held evaluation and exact resume points."""
import argparse,os,sys,time,math,resource,json
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
from network import Builder
from tutor import paired
from pretrain import score
from refine import atomic

def batch(seed,n,features,arm='train',mix='mixed'):
    k=seed%10
    # Train only on domains 0,1. Reserve the third grammar for diagnostics.
    if arm=='train':
        domain=int(k not in (0,1))
        partial=k in (3,5,7,9)
        width=(32 if k in (3,7) else 64) if partial else 256
        feedback=(mix=='mixed' and k in (5,7))
        if mix=='total':width=256
    else:
        domain=2
        width=256 if arm=='full' else 32
        feedback=arm=='feedback'
    x,y,info=paired(seed,n,domain,width,feedback,features)
    return torch.from_numpy(x),torch.from_numpy(y).flatten(1),info

def train(args):
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();cpu=time.process_time()
    cfg=dict(h=args.h,features=args.features,depth=args.depth,triangle=args.triangle)
    control={k:v for k,v in vars(args).items() if k not in ['out','threads','until','device']}
    model=Builder(**cfg).to(args.device)
    nweights=sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(config=cfg,params=nweights,setting=control)),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.975),weight_decay=.015)
    state=args.out/'state.pt'
    step=used=extra=0
    wall=proc=0.
    hist=[]
    if state.exists():
        obj=torch.load(state,map_location=args.device,weights_only=True)
        if obj['control']!=control:raise ValueError('control mismatch')
        model.load_state_dict(obj['weights'])
        opt.load_state_dict(obj['optimizer'])
        step,used,extra,wall,proc,hist=[obj[k] for k in ('step','tokens','cex','elapsed','cpu','history')]
        print('restored',step,flush=True)
    valid={s:[batch(84_000_000_000+i,128,args.features,s) for i in range(6)] for s in ('full','feedback','random')}
    @torch.no_grad()
    def evaluate():
        model.eval()
        res={}
        for name,groups in valid.items():
            hits=[]
            for x,y,_ in groups:
                y=y.to(args.device)
                z=model(x.to(args.device))
                hits.append(torch.cat([score(z,y),F.cross_entropy(z,y,reduction='none')[:,None]],1))
            res[name]=[round(t,5) for t in torch.cat(hits).mean(0).tolist()]
        return res
    def package():
        return dict(control=control,config=cfg,weights=model.state_dict(),step=step,params=nweights,
                    history=hist,cex=extra,tokens=used,elapsed=wall+time.monotonic()-start,cpu=proc+time.process_time()-cpu)
    if not step:
        hist.append(dict(step=0,validation=evaluate()))
        atomic(args.out/'initial.pt',package())
    stop=min(args.steps,args.until or args.steps)
    stats=torch.zeros(3,device=args.device)
    count=0
    while step<stop:
        x,y,info=batch(27_000_000_000+args.seed*1_000_000+step,args.batch,args.features,mix=args.mix)
        x,y=x.to(args.device),y.to(args.device)
        used+=int(info[:,0].sum());extra+=int(info[:,1].sum())
        warm=min(1.,(step+1)/min(150,args.steps//8+1))
        lr=args.lr*warm*(.1+.9*math.cos(math.pi*step/(2*args.steps))**2)
        for g in opt.param_groups:g['lr']=lr
        model.train();opt.zero_grad(set_to_none=True)
        z=model(x)
        logp=F.log_softmax(z,-1)
        loss=-(y*logp).sum(-1)
        if args.mass:
            hit=-logp.masked_fill(y<=0,-1e9).logsumexp(-1)
            loss=loss*(1-args.mass)+hit*args.mass
        loss=loss.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step();step+=1
        with torch.no_grad():
            stats[:2]+=score(z,y).sum(0)
            stats[2]+=loss*args.batch
            count+=args.batch
        if step%args.log==0 or step==stop:
            elapsed=wall+time.monotonic()-start
            row=dict(step=step,loss_hit=(stats/count).tolist(),lr=lr,tokens=used,counterexamples=extra,
                     tokens_s=round(used/elapsed,2),examples_s=round(step*args.batch/elapsed,2),
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            hist.append(row)
            if step%args.save==0 or step==stop:
                row.update(validation=evaluate(),cpu=proc+time.process_time()-cpu,wall=elapsed)
                atomic(state,dict(**package(),optimizer=opt.state_dict()))
            print(json.dumps(row),flush=True)
            count=0;stats.zero_()
    if step==args.steps:
        obj=package()
        atomic(args.out/'final.pt',obj)
        del obj['weights']
        (args.out/'summary.json').write_text(json.dumps(obj,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    for name,d in dict(h=64,features=40,depth=3,seed=314,batch=96,threads=1,steps=6400,save=400,log=100,until=0).items():
        p.add_argument('--'+name,default=d,type=int)
    p.add_argument('--lr',type=float,default=.0018)
    p.add_argument('--mass',type=float,default=.5)
    p.add_argument('--mix',choices=['mixed','random','total'],default='mixed')
    p.add_argument('--triangle',action='store_true')
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    train(p.parse_args())
