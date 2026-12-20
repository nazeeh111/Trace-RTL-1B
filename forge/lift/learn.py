"""Distill completed synthesis programs into a residual cost-to-go network.

A forward pass estimates the remaining number of area units for each admissible
next specification. The training loss combines that target with a ranking
loss over alternative programs at the same step. Positive actions are backed
by complete, exhaustively verified solutions.
"""
from pathlib import Path
import json,os,time,resource,sqlite3,sys,hashlib,argparse,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from decoder import F,expand,apply,choices,analytic,instructions
from algebra import verify,finish
# A second, unrelated corpus module serves Boolean gate synthesis.
# Resolve word trajectories by package when both decoders are loaded.
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
from lift.corpus import read,source_hash,digest
from cells import isolate,identity,lookup,ROOT
sys.path.append(str(ROOT/'recover'))
from package import store,read as tensors,quantize_model

class Cost(nn.Module):
    def __init__(self,h=80,layers=3):
        super().__init__()
        self.register_buffer('mu',torch.zeros(F))
        self.register_buffer('sigma',torch.ones(F))
        self.inp=nn.Linear(F,h)
        self.hidden=nn.ModuleList([nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h)) for _ in range(layers)])
        self.out=nn.Linear(h,1)
    def forward(self,x):
        x=((x-self.mu)/self.sigma).clamp(-5,5)
        h=fn.silu(self.inp(x))
        for block in self.hidden:h=fn.silu(h+.45*block(h))
        return 8+fn.softplus(self.out(h).squeeze(-1)+1.25)*30

class Scorer:
    def __init__(self,path,q8=False):
        info,weights=tensors(path)
        if info['kind']!='quotient-v1' or info['code']!=source_hash():raise ValueError('grammar revision')
        config=info['config']
        if not 4<=config['h']<=512 or not 0<=config['layers']<=12:raise ValueError('model width')
        net=Cost(**config)
        net.load_state_dict(weights)
        self.net=quantize_model(net) if q8 else net.eval()
    @torch.inference_mode()
    def __call__(self,parent,y,costs):
        return self.net(torch.from_numpy(y)).numpy()

def transitions(task,trial,k,seed):
    tokens,act=choices(len(task.divisors))
    state=task.spec()
    rng=np.random.default_rng(seed)
    residual=trial['cost']
    for i,pair in enumerate(trial['path']):
        goal=tokens.index(tuple(pair))
        _,ids,feat,hit,x=expand(task,state,500)
        loc=np.flatnonzero(ids==goal)
        if len(loc)!=1:raise ArithmeticError('noncanonical trajectory')
        ix=int(loc[0])
        costs=act[ids,2].astype(np.float32)
        # Preserve realistic confusers. Easy negatives alone reward a
        # length heuristic that stalls on coupled requirements.
        value=costs+analytic(feat)*(~hit)
        ranked=np.argsort(value+rng.gumbel(size=len(value))*6,kind='stable')
        group=list(dict.fromkeys([ix]+ranked[:k//2].tolist()+rng.permutation(len(value)).tolist()))[:k]
        sample=np.zeros((k,F+3),np.float32)
        j=len(group)
        sample[:j,:F]=feat[group]
        sample[:j,F]=costs[group]
        sample[:j,F+1]=hit[group]
        sample[:j,F+2]=1
        yield x,sample,float(residual)
        state=apply(task,state,goal)
        residual-=int(costs[ix])
    if residual or finish(task,state) is None:raise ValueError('trajectory reconstruction')

def prepare(args):
    cells=lookup(args.cells) if args.cells else None
    with sqlite3.connect(f'file:{args.input}?mode=ro',uri=True) as db:
        mark=db.execute('select max(seed) from problems').fetchone()[0]
    if mark is None or mark<args.stop-1:raise ValueError('incomplete input')
    snapshot=list(read(args.input,args.stop))
    rows=[];digesting=hashlib.sha256()
    changed=0;n=0
    for seed,key,task,trials in snapshot:
        successes=[t for t in trials if t['cost']]
        if not successes:continue
        selected=min(successes,key=lambda t:t['cost'])
        if args.teacher=='first':selected=successes[0]
        elif args.teacher=='cells':
            def metric(t):
                a,s=cells[identity(isolate(task,t['plan']))]
                return (int(s<0),a,-s,t['cost'])
            actual=min(successes,key=metric)
            changed+=actual['plan']!=selected['plan']
            selected=actual
        verify(task,selected['plan'])
        n+=1
        digesting.update((key+json.dumps(selected['path'])).encode())
        for feat,alts,cost in transitions(task,selected,args.negatives,seed):
            rows.append((feat,alts,cost,seed))
    x,q,values,seeds=[torch.from_numpy(np.asarray(z)) for z in zip(*rows)]
    values=values.float()
    fit=seeds%11!=0
    return (x,q,values),fit,dict(selection=digesting.hexdigest(),roots=n,rows=len(x),changed=changed,
        cpu_train_rows=int(fit.sum()),valid_rows=int((~fit).sum()))

def objective(net,x,actions,cost,trade):
    b,k,_=actions.shape
    scores=net(torch.cat((x[:,None],actions[:,:,:F]),dim=1).reshape(-1,F)).reshape(b,k+1)
    pred=scores[:,0]
    step=actions[:,:,F]
    stop=actions[:,:,F+1]
    allowed=actions[:,:,F+2]>0
    visits=step+scores[:,1:]*(1-stop)
    # Multiple actions may induce the same value features or terminate
    # immediately at the same total cost.
    equiv=(actions[:,:,:F+2]==actions[:,0:1,:F+2]).all(2)
    positive=equiv|((stop==1)&(step<=cost[:,None]))
    logits=(-visits/5.).masked_fill(~allowed,-1e5)
    logp=fn.log_softmax(logits,dim=1)
    ranking=-logp.masked_fill(~positive,-1e5).logsumexp(-1)
    value=fn.smooth_l1_loss(pred/10,cost/10,reduction='none')
    bellman=fn.smooth_l1_loss(visits[:,0]/10,cost/10,reduction='none')
    loss=(value+bellman)*.5+trade*ranking
    success=positive.gather(1,logits.argmax(1,keepdim=True)).squeeze(1).float()
    return loss.mean(),torch.stack([loss.detach(),value.detach(),ranking.detach(),success,(pred.detach()-cost).abs()],1)

def atomic(path,value):
    tmp=path.with_suffix('.part')
    torch.save(value,tmp)
    os.replace(tmp,path)

def train(args):
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    begin=time.monotonic();start=time.process_time()
    data,fit,stats=prepare(args)
    print(stats,'data cpu',round(time.process_time()-start,2),flush=True)
    cfg=dict(h=args.h,layers=args.layers)
    model=Cost(**cfg)
    model.mu.copy_(data[0][fit].mean(0))
    model.sigma.copy_(data[0][fit].std(0).clamp_min(.06))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.035)
    ctrl=dict(seed=args.seed,steps=args.epochs,h=args.h,layers=args.layers,batch=args.batch,trade=args.trade,lr=args.lr,
        stop=args.stop,teacher=args.teacher,negatives=args.negatives,selection=stats['selection'])
    meta=dict(kind='quotient-v1',config=cfg,control=ctrl,code=source_hash(),parameters=sum(p.numel() for p in model.parameters()))
    checkpoint=args.out/'state.pt'
    history=[];epoch=0;best=math.inf;prior=[0.,0.]
    if checkpoint.is_file():
        raw=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if meta!=raw['meta']:raise ValueError('checkpoint changes')
        model.load_state_dict(raw['model']);opt.load_state_dict(raw['opt'])
        epoch,history,best,prior=(raw[k] for k in ['epoch','history','best','duration'])
        print('resume',epoch)
    else:
        store(args.out/'initial.safetensors',model.state_dict(),dict(meta,epoch=0))
    def operate(indices):
        return objective(model,*(v[indices] for v in data),args.trade)
    def summarize(rows):
        return [round(float(v),5) for v in torch.cat(rows).mean(0)]
    ids=torch.nonzero(fit).flatten()
    held=torch.nonzero(~fit).flatten()
    while epoch<min(args.epochs,args.until or args.epochs):
        model.train()
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(args.seed*1234567+epoch))
        lr=args.lr*(.08+.92*math.cos(math.pi*epoch/(2*args.epochs))**2)
        for group in opt.param_groups:group['lr']=lr
        rows=[]
        for idx in ids[order].split(args.batch):
            opt.zero_grad(set_to_none=True)
            loss,measure=operate(idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            rows.append(measure)
        epoch+=1
        model.eval()
        with torch.no_grad():
            val=summarize([operate(idx)[1] for idx in held.split(args.batch)])
        dur=[prior[0]+time.process_time()-start,prior[1]+time.monotonic()-begin]
        row=dict(epoch=epoch,fit=summarize(rows),val=val,cpu=round(dur[0],3),wall=round(dur[1],3),
                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        history.append(row)
        if val[0]<best:
            best=val[0];store(args.out/'best.safetensors',model.state_dict(),dict(meta,epoch=epoch))
        if epoch%3==0 or epoch==args.epochs or epoch==args.until:
            print(json.dumps(row),flush=True)
            atomic(checkpoint,dict(meta=meta,history=history,model=model.state_dict(),opt=opt.state_dict(),duration=dur,epoch=epoch,best=best))
    if epoch==args.epochs:
        store(args.out/'last.safetensors',model.state_dict(),dict(meta,epoch=epoch))
        (args.out/'results.json').write_text(json.dumps(dict(meta=meta,stats=stats,history=history),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cells',type=Path)
    p.add_argument('--teacher',choices=['first','best','cells'],default='best')
    for k,v in [('stop',1000),('seed',319),('h',80),('layers',2),('epochs',30),('negatives',16),('batch',128),('until',0)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--trade',type=float,default=.7)
    train(p.parse_args())
