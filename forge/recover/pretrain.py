"""Generate, train, measure and resume the inverse circuit task without a stored corpus."""
import argparse,os,sys,resource,time,json,math
from pathlib import Path
import numpy as np
from stream import batch
from network import *

def times(device):
    if device=='cuda':torch.cuda.synchronize()
    return time.monotonic()
def score(pred,label):
    hit=label.gather(1,pred.topk(5,dim=1).indices)>0
    return torch.stack([hit[:,0],hit.any(-1)],-1).float()
def data(seed,args,mode=1):
    x,label,size=batch(seed,b=args.batch,n=args.n,lo=2,hi=args.n-1,mode=mode,f=args.features)
    return torch.from_numpy(x).to(args.device),torch.from_numpy(label).to(args.device).flatten(1),size
@torch.no_grad()
def evaluate(model,args):
    rows={}
    for mode in [1,2,3]:
        obs=[]
        for i in range(4):
            x,y,size=data(10000000127+mode*4096+i,args,mode)
            s=score(model(x),y);ref=score(small_oracle(x),y)
            obs.append(torch.cat([s,ref],-1))
        rows[mode]=[round(v,5) for v in torch.cat(obs,0).mean(0).tolist()]
    return rows

def run(args):
    if args.device=='cpu':torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    p=args.out/'state.pt'
    cfg=dict(h=args.hidden,depth=args.depth,features=args.features)
    m=Builder(**cfg).to(args.device)
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.02)
    first=0
    best=-1
    control={k:v for k,v in vars(args).items() if k not in ('out','threads','device','until')}
    previous=[0.,0.]
    if p.exists():
        state=torch.load(p,map_location=args.device,weights_only=True)
        if control!=state['control']:raise ValueError('resume configuration mismatch')
        m.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        first=state['step'];best=state['best'];previous=state['duration']
        print('resume',first,flush=True)
    def export(name,**extra):
        tmp=args.out/(name+'.partial')
        torch.save(dict(config=cfg,weights=m.state_dict(),control=control,step=step,**extra),tmp)
        os.replace(tmp,args.out/name)
    def log(row):
        with (args.out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    np_=sum(p.numel() for p in m.parameters())
    step=first
    init=times(args.device);cpu=time.process_time()
    if first==0:
        export('initial.pt')
        log(dict(step=0,params=np_,device=args.device,initial=evaluate(m,args)))
    last=times(args.device)
    count=0;summary=torch.zeros(3,device=args.device)
    stop=min(args.steps,args.until or args.steps)
    for i in range(first,stop):
        step=i+1
        x,y,_=data(args.seed*1000000+i,args)
        warm=min(1,step/max(1,min(200,args.steps//10)))
        lr=args.lr*warm*(.1+.9*(.5+.5*math.cos(i*math.pi/args.steps)))
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        pred=m(x)
        loss=F.cross_entropy(pred,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        count+=args.batch
        with torch.no_grad():
            summary[:2]+=score(pred,y).sum(0)
            summary[2]+=loss*args.batch
        if step%args.log==0 or step==stop:
            now=times(args.device)
            row=dict(step=step,lr=lr,train=(summary/count).tolist(),circuits_s=round(count/(now-last),2),
                     gate_tokens_s=round(count*(args.n+1)/2/(now-last),2),
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if step%args.save==0 or step==stop:
                val=evaluate(m,args)
                row['validation']=val
                if val[1][0]>best:
                    best=val[1][0];export('best.pt')
                duration=[previous[0]+times(args.device)-init,previous[1]+time.process_time()-cpu]
                row['duration']=duration
                export('state.pt',optimizer=opt.state_dict(),duration=duration,best=best)
            log(row);count=0;summary.zero_();last=times(args.device)
    if step==args.steps: export('final.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    for k,v in dict(hidden=64,depth=3,features=16,batch=128,seed=113,threads=2,steps=20000,n=8,log=100,save=500,until=0).items():
        p.add_argument('--'+k,default=v,type=int)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(p.parse_args())
