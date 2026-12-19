"""Counterfactual training with identical programs and a fixed observation count."""
import torch, numpy as np
import torch.nn.functional as F
from pathlib import Path
from pretrain import score
from network import Builder
from tutor import paired
import hashlib,json,os,resource,argparse,time,math

def atomic(path,obj):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def sample(seed,batch,width,arm,domain=1,features=16):
    x,y,stats=paired(seed,batch,domain,256 if arm=='full' else width,arm=='cex',features)
    return torch.from_numpy(x),torch.from_numpy(y).flatten(1),stats

@torch.inference_mode()
def evaluate(model,cases):
    model.eval()
    result={}
    for name,groups in cases.items():
        by=[]
        for x,y,_ in groups:
            pred=model(x)
            by.append(torch.cat([score(pred,y),F.cross_entropy(pred,y,reduction='none')[:,None]],1))
        result[name]=[round(t,6) for t in torch.cat(by).mean(0).tolist()]
    return result

def run(args):
    torch.set_num_threads(args.threads)
    initial=torch.load(args.initial,weights_only=True,map_location='cpu')
    h=hashlib.sha256(args.initial.read_bytes()).hexdigest()
    cfg=initial['config']
    args.out.mkdir(parents=True,exist_ok=True)
    # Record the exact pre-update network. Validation is descriptive. No selection.
    B=args.batch
    validation={arm:[sample(95_000_000_000+i,B,args.width,arm,2,cfg['features']) for i in range(4)]
                for arm in ('random','cex','full')}
    for seed in args.seeds:
        for arm in args.arms:
            basename=f'{arm}-{seed}'
            state=args.out/(basename+'-state.pt')
            torch.manual_seed(seed)
            model=Builder(**cfg)
            model.load_state_dict(initial['weights'])
            optim=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.02)
            spec=dict(steps=args.steps,init=h,pretrain_step=initial['step'],arm=arm,seed=seed,lr=args.lr,width=args.width,batch=B)
            step=cex=tokens=0
            cpu=duration=0.
            history=[]
            if state.exists():
                p=torch.load(state,weights_only=True,map_location='cpu')
                if p['control']!=spec:raise ValueError('run changed')
                model.load_state_dict(p['weights'])
                optim.load_state_dict(p['optimizer'])
                step,cex,tokens,cpu,duration,history=[p[k] for k in ('step','counterexamples','tokens','cpu','wall','history')]
            print(json.dumps(dict(run=spec,resume=step)),flush=True)
            start=time.monotonic();proc=time.process_time()
            if not step:
                history.append(dict(step=0,validation=evaluate(model,validation)))
            running=torch.zeros(3);n=0
            while step<args.steps:
                x,y,meta=sample(12_000_000_000+seed*1_000_000+step,B,args.width,arm,features=cfg['features'])
                cex+=int(meta[:,1].sum())
                tokens+=int(meta[:,0].sum())
                lr=args.lr*(.2+.8*math.cos(step*math.pi/(2*args.steps))**2)
                for group in optim.param_groups:group['lr']=lr
                model.train();optim.zero_grad(set_to_none=True)
                z=model(x)
                loss=F.cross_entropy(z,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optim.step()
                step+=1
                with torch.no_grad():
                    n+=B;running[:2]+=score(z,y).sum(0);running[2]+=loss*B
                if step%args.checkpoint==0 or step==args.steps:
                    elapsed=duration+time.monotonic()-start
                    row=dict(step=step,arm=arm,seed=seed,train=(running/n).tolist(),
                             examples=step*B,counterexamples=cex,gate_tokens=tokens,
                             circuits_s=step*B/elapsed,validation=evaluate(model,validation),
                             rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    history.append(row)
                    obj=dict(config=cfg,control=spec,step=step,weights=model.state_dict(),counterexamples=cex,tokens=tokens,
                             cpu=cpu+time.process_time()-proc,wall=duration+time.monotonic()-start,history=history)
                    atomic(state,dict(**obj,optimizer=optim.state_dict()))
                    if step==args.steps:
                        atomic(args.out/(basename+'.pt'),obj)
                        del obj['weights']
                        (args.out/(basename+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
                    print(json.dumps(row),flush=True)
                    running.zero_();n=0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('initial',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[17,42,93])
    p.add_argument('--arms',nargs='+',choices=['random','cex','full'],default=['random','cex','full'])
    for name,default in dict(batch=96,width=24,steps=1600,threads=1,checkpoint=400).items():
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--lr',type=float,default=.00035)
    run(p.parse_args())
