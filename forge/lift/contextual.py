"""Task-conditioned cost learning using a pretrained causal model or raw features.

The base receives twelve soft tokens. The two readout tokens predict an update
to the value function used throughout one search. Only the final MLP down
projection is adapted in TinyLlama. The residual network is common to all arms.
"""
import argparse,json,math,resource,sqlite3,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from learn import Cost,objective,store,tensors,atomic,prepare,quantize_model
from corpus import read,signature,source_hash,digest
from semantic import initialize,infer,unpack,feature,describe,REV,Backbone
from adapt import read as end_norm,norm

def inputs(tuples):
    x,z,u=zip(*[(a,*unpack(b)) for a,b in tuples])
    return tuple(torch.from_numpy(np.stack(s).astype(np.float32)) for s in (x,z,u))

class Conditional(nn.Module):
    def __init__(self,mode='lora',h=80,layers=2,rank=12,d=24,center=False):
        super().__init__()
        self.mode=mode
        self.center=center
        if center and mode in ('fixed','lora'):
            self.register_buffer('average',torch.zeros(2,2048))
            self.register_buffer('spread',torch.ones(2,2048))
            self.register_buffer('common',torch.zeros(2,5632))
        self.cost=Cost(h,layers)
        self.register_buffer('mean',torch.zeros(180))
        self.register_buffer('std',torch.ones(180))
        self.register_buffer('end',torch.ones(2048))
        if mode=='lora':
            self.a=nn.Linear(5632,rank,bias=False)
            self.b=nn.Linear(rank,2048,bias=False)
            nn.init.zeros_(self.b.weight)
        if mode!='static':
            self.project=nn.Linear(180,d*2) if mode=='local' else nn.Linear(2048,d)
            self.head=nn.Linear(d*2,h+1,bias=False)
            nn.init.zeros_(self.head.weight)

    def condition(self,x,z,u,remove=False,off=False):
        if self.mode=='static' or off:return None
        if self.mode=='local':
            q=self.project(((x-self.mean)/self.std).clamp(-6,6))
        else:
            if self.mode=='lora' and not remove:
                residual=u-self.common if self.center else u
                z=z+self.b(self.a(residual))
            q=fn.layer_norm(norm(z,self.end),(2048,))
            if self.center:q=((q-self.average)/self.spread).clamp(-5,5)
            q=self.project(fn.dropout(q,.04,self.training)).flatten(1)
            if self.center:q=fn.layer_norm(q,(q.size(-1),))
        return self.head(fn.dropout(q.tanh(),.08,self.training))*.08

    def score(self,y,modulation):
        if modulation is None:return self.cost(y)
        net=self.cost
        h=fn.silu(net.inp(((y-net.mu)/net.sigma).clamp(-5,5)))
        for block in net.hidden:h=fn.silu(h+.45*block(h))
        delta=modulation.view(len(modulation),1,-1)
        reshape=h.reshape(len(delta),-1,h.shape[-1])
        v=(reshape*delta[:,:,:-1]).sum(-1)+delta[:,:,-1]
        return 8+fn.softplus(net.out(h).squeeze(-1)+v.flatten()+1.25)*30

class Bound:
    def __init__(self,net,parameters):
        self.net=net
        self.parameters=parameters
    @torch.inference_mode()
    def __call__(self,parent,y,costs):
        if not len(y):return np.empty(0,np.float32)
        return self.net.score(torch.from_numpy(y),self.parameters).numpy()

class Guide:
    def __init__(self,path,backbone=None,q8=False,remove=False,off=False):
        info,w=tensors(path)
        if info['kind']!='conditional-lane-v1' or info['code']!=source_hash() or info['backbone']!=REV:
            raise ValueError('unexpected model')
        cfg=info['config']
        if cfg['mode'] not in ('static','lora','fixed','local') or any(not 1<=cfg[k]<=256 for k in ('rank','d','h')) or not 1<=cfg['layers']<=8:
            raise ValueError('model config')
        net=Conditional(**cfg)
        net.load_state_dict(w)
        self.net=quantize_model(net) if q8 else net.eval()
        self.base=backbone
        self.off=off
        self.remove=remove

    @torch.inference_mode()
    def batch(self,tasks,precomputed=None):
        if self.off or self.net.mode=='static':return [Bound(self.net,None)]*len(tasks)
        if self.net.mode=='local':
            args=(torch.from_numpy(np.stack([feature(describe(t)) for t in tasks])),None,None)
        else:
            if precomputed is None:
                if self.base is None:raise ValueError('backbone required')
                precomputed=infer(self.base,tasks)
            args=inputs(precomputed)
        params=self.net.condition(*args,remove=self.remove)
        return [Bound(self.net,p) for p in params.split(1)]

    def condition(self,task):return self.batch([task])[0]

def dataset(args):
    data,mask,stats=prepare(args)
    db=sqlite3.connect(args.context)
    initialize(db)
    contexts={s:(k,np.frombuffer(x,np.float32),blob) for k,s,x,blob in db.execute(
        'select signature,seed,x,z from context where seed<?',(args.stop,))}
    db.close()
    rows=[]
    ctr=[]
    idx=[]
    sha=hashlib.sha256()
    for seed,key,task,tt in read(args.input,args.stop):
        good=[t for t in tt if t['cost']]
        if not good:continue
        if args.teacher=='best':chosen=min(good,key=lambda a:a['cost'])
        elif args.teacher=='first':chosen=good[0]
        else:raise ValueError('teacher')
        k,x,blob=contexts[seed]
        if k!=key or not np.array_equal(x,feature(describe(task))):raise ValueError('context alignment')
        sha.update((key+json.dumps(chosen['path'])).encode())
        idx.extend([len(rows)]*len(chosen['path']))
        ctr.append(seed%11!=0)
        rows.append((x,blob))
    ix=torch.tensor(idx)
    train=torch.tensor(ctr)
    if sha.hexdigest()!=stats['selection'] or not torch.equal(train[ix],mask):raise ValueError('unaligned objectives')
    return data,mask,stats,inputs(rows),train,ix

def train(args):
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    start=time.process_time();begin=time.monotonic()
    data,fit,stats,ctx,train,ix=dataset(args)
    print('stats',stats,'cpu',round(time.process_time()-start,3),flush=True)
    for mode in args.modes:
        target=args.out/f'{mode}-{args.seed}'
        target.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(args.seed)
        cfg=dict(mode=mode,h=80,layers=2,rank=args.rank,d=args.d)
        if args.center:cfg['center']=True
        net=Conditional(**cfg)
        net.cost.mu.copy_(data[0][fit].mean(0))
        net.cost.sigma.copy_(data[0][fit].std(0).clamp_min(.06))
        net.mean.copy_(ctx[0][train].mean(0))
        net.std.copy_(ctx[0][train].std(0).clamp_min(.015))
        if mode in ('fixed','lora'):net.end.copy_(end_norm(args.base))
        if args.center and mode in ('fixed','lora'):
            h=fn.layer_norm(norm(ctx[1][train],net.end),(2048,))
            net.average.copy_(h.mean(0))
            net.spread.copy_(h.std(0).clamp_min(.004))
            net.common.copy_(ctx[2][train].mean(0))
        opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.035)
        ctrl={k:getattr(args,k) for k in ['stop','seed','teacher','epochs','lr','trade','negatives','batch']}
        meta=dict(kind='conditional-lane-v1',code=source_hash(),config=cfg,backbone=REV,control=ctrl,
                  selection=stats['selection'],parameters=sum(p.numel() for p in net.parameters()))
        path=target/'resume.pt'
        epoch=0;best=math.inf;hist=[];prior=[0.,0.]
        if path.exists():
            r=torch.load(path,weights_only=True,map_location='cpu')
            if r['meta']!=meta:raise ValueError('resume mismatch')
            net.load_state_dict(r['weights']);opt.load_state_dict(r['opt'])
            epoch,best,hist,prior=[r[k] for k in ['epoch','best','hist','time']]
            torch.set_rng_state(r['rng'])
            print('resume',mode,epoch,flush=True)
        else:store(target/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
        def call(group):
            params=net.condition(*(c[ix[group]] for c in ctx))
            return objective(lambda y:net.score(y,params),*(v[group] for v in data),args.trade)
        def avg(rows):return [round(float(x),6) for x in torch.cat(rows).mean(0)]
        ids=fit.nonzero().flatten();val=(~fit).nonzero().flatten()
        t=time.process_time();w=time.monotonic()
        while epoch<min(args.until or args.epochs,args.epochs):
            net.train()
            order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(args.seed*1234567+epoch))
            for param in opt.param_groups:param['lr']=args.lr*(.08+.92*math.cos(math.pi*epoch/(2*args.epochs))**2)
            measure=[]
            for group in ids[order].split(args.batch):
                opt.zero_grad(set_to_none=True)
                obj,values=call(group)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                measure.append(values)
            epoch+=1
            net.eval()
            with torch.no_grad():res=avg([call(g)[1] for g in val.split(args.batch)])
            tm=[prior[0]+time.process_time()-t,prior[1]+time.monotonic()-w]
            row=dict(epoch=epoch,fit=avg(measure),val=res,cpu=round(tm[0],3),wall=round(tm[1],3),
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            hist.append(row)
            if res[0]<best:
                best=res[0]
                store(target/'best.safetensors',net.state_dict(),dict(meta,epoch=epoch))
            if epoch%4==0 or epoch==args.epochs or epoch==args.until:
                print(mode,json.dumps(row),flush=True)
                atomic(path,dict(meta=meta,weights=net.state_dict(),epoch=epoch,best=best,hist=hist,opt=opt.state_dict(),
                                 time=tm,rng=torch.get_rng_state()))
        if epoch==args.epochs:
            store(target/'last.safetensors',net.state_dict(),dict(meta,epoch=epoch))
            (target/'results.json').write_text(json.dumps(dict(meta=meta,stats=stats,history=hist),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('input','context','base','out'):p.add_argument(k,type=Path)
    p.add_argument('--modes',nargs='+',choices=['lora','fixed','local','static'],default=['lora','fixed','local','static'])
    p.add_argument('--teacher',choices=['first','best'],default='best')
    for k,v in [('seed',319),('rank',12),('d',24),('stop',600),('epochs',24),('negatives',16),('batch',128),('until',0)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--trade',type=float,default=.7)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--center',action='store_true')
    p.set_defaults(cells=None)
    train(p.parse_args())
