"""A learned, antisymmetric comparator of SAT-aligned circuit definitions."""
import sys,sqlite3,zlib
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
from phase.frontier import signature
from package import store,read,quantize_model
import torch
from torch import nn
from torch.nn import functional as F
import time,resource,hashlib,math,json,argparse
KIND='aligned-flow-v1'
DIM=42+32+60

class Rival(nn.Module):
    """Bound deviations from a typed area prior and compare both directions."""
    def __init__(self,width=48):
        super().__init__()
        self.register_buffer('mu',torch.zeros(DIM))
        self.register_buffer('scale',torch.ones(DIM))
        self.encode=nn.Sequential(nn.Linear(DIM,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.energy=nn.Linear(width,1)
        self.compare=nn.Sequential(nn.Linear(width*3,width),nn.SiLU(),nn.Linear(width,width//2),
                                   nn.SiLU(),nn.Linear(width//2,1))
    def project(self,x,prior):
        z=self.encode(((x-self.mu)/self.scale).clamp(-6,6))
        correction=.7*self.energy(z).squeeze(-1)
        return z,torch.log(prior+.55)+correction.tanh()
    def match(self,a,b,ea,eb):
        # Keep a calibrated scalar potential. A second head sees which
        # differences matter in the context of the two possible fan-ins.
        def assess(u,v):return self.compare(torch.cat((u,v,(u-v).abs()),1)).squeeze(-1)
        return ea-eb+.45*(assess(a,b)-assess(b,a)).tanh()
    def forward(self,x,t,left,right):
        z,e=self.project(x,t)
        return self.match(z[left],z[right],e[left],e[right]),e

def dataset(path,stop):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        if db.execute('select code from header').fetchall()!=[(signature(),)]:raise ValueError('pair cache')
        data={k:[] for k in ['fit','dev','mixed']}
        manifest=hashlib.sha256()
        rows=db.execute('select * from parts where seed<? order by seed',(stop,))
        i=-1
        for i,fold,kind,dig,n,m,xx,yy,ll,report,duration in rows:
            manifest.update((str(i)+fold+kind+dig).encode())
            if not m:continue
            x=np.frombuffer(zlib.decompress(xx),dtype=np.float32).reshape(n,DIM)
            y=np.frombuffer(zlib.decompress(yy),dtype=np.float32).reshape(n,5)
            pairs=np.frombuffer(zlib.decompress(ll),dtype=np.int32).reshape(m,2)
            for a in (x,y,pairs):manifest.update(a)
            data[fold].append((x,y,pairs,i))
        if i<stop-1:raise ValueError('incomplete cache')
    batches={}
    for name,group in data.items():
        x,y,indices,parents=zip(*group)
        start=np.cumsum([0]+[len(v) for v in x[:-1]])
        ids=np.concatenate([a+b for a,b in zip(indices,start)]).astype(np.int64)
        origin=np.concatenate([np.repeat(i,len(q)) for i,q in zip(parents,indices)])
        batches[name]=tuple(torch.from_numpy(v) for v in
                (np.concatenate(x),np.concatenate(y),ids[:,0].copy(),ids[:,1].copy(),origin))
    return batches,manifest.hexdigest()

def loss(net,x,y,l,r,source):
    z,local=torch.unique(torch.cat((l,r)),return_inverse=True)
    left,right=local.chunk(2)
    yy=y[z]
    delta,e=net(x[z],yy[:,1],left,right)
    key=4 if source=='circuit' else 3
    cost=(yy[:,key]+.55).log()
    advantage=cost[left]-cost[right]
    if source=='value':return F.smooth_l1_loss(e,cost,beta=.16)
    # Keep the control's circuit targets dimensionless. They supervise
    # the same pair log ratios, with no local mapped labels.
    scale=6. if source=='circuit' else 4.
    soft=F.binary_cross_entropy_with_logits(delta*scale,(advantage*scale).sigmoid())
    point=F.smooth_l1_loss(delta,advantage,beta=.15)
    anchor=0. if source=='circuit' else .23*F.smooth_l1_loss(e,cost,beta=.14)
    return soft+.7*point+anchor

@torch.inference_mode()
def evaluate(net,fold):
    x,y,l,r,groups=fold
    z,e=net.project(x,y[:,1])
    rows=[]
    for i in range(0,len(l),4096):
        a,b=l[i:i+4096],r[i:i+4096]
        rows.append(net.match(z[a],z[b],e[a],e[b]))
    estimated=torch.cat(rows)
    dy=(y[l,3]+.55).log()-(y[r,3]+.55).log()
    use=dy.abs()>=.08
    def summary(d):
        q=d[use]*dy[use]
        agree=(q>0).float()+.5*(q==0)
        errors=1.-agree
        g=groups[use]
        def grouped(vals):
            sums=vals.new_zeros(int(g.max())+1).index_add_(0,g,vals)
            sizes=torch.bincount(g);keep=sizes>0
            return float((sums[keep]/sizes[keep]).mean())
        return {'accuracy':round(float(agree.mean()),6),'parent_accuracy':round(grouped(agree),6),
                'cost_regret':round(float((errors*(y[l,3]-y[r,3]).abs()[use]).mean()),6),
                'absolute':round(float((d-dy).abs().mean()),6)}
    return dict(n=len(l),signals=len(x),decisive=int(use.sum()),roots=len(torch.unique(groups)),
                model=summary(estimated),potential=summary(e[l]-e[r]),
                **{name:summary((y[l,k]+.55).log()-(y[r,k]+.55).log())
                   for k,name in enumerate(['and','typed','virtual'])})

class Duel:
    def __init__(self,path,q8=False):
        meta,w=read(path)
        if (meta.get('kind')!=KIND or meta.get('features')!=signature()
                or not 4<=meta['width']<=256):raise ValueError('comparator weights')
        net=Rival(meta['width'])
        net.load_state_dict(w)
        self.net=quantize_model(net) if q8 else net.eval()
    @torch.inference_mode()
    def predict(self,feat,typed,l,r):
        x=torch.as_tensor(feat,dtype=torch.float32)
        y=torch.as_tensor(typed,dtype=torch.float32)
        e,_=self.net(x,y,torch.as_tensor(l),torch.as_tensor(r))
        if not torch.isfinite(e).all():raise ArithmeticError('invalid network')
        return e.tolist()

def train(args,batches,manifest,seed,source,setup_cpu):
    path=args.out/f'{source}-{seed}'
    path.mkdir(exist_ok=True,parents=True)
    t=time.process_time();w=time.monotonic()
    torch.manual_seed(seed)
    net=Rival(args.width)
    x,y,l,r,groups=batches['fit']
    net.mu.copy_(x.mean(0));net.scale.copy_(x.std(0).clamp_min(.10))
    meta=dict(kind=KIND,features=signature(),manifest=manifest,seed=seed,source=source,
              epochs=args.epochs,batch=args.batch,lr=args.lr,width=args.width,stop=args.stop,
              weights=sum(p.numel() for p in net.parameters()))
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.012)
    state=path/'checkpoint.pt'
    rand=torch.Generator().manual_seed(seed+59)
    best=math.inf;history=[];elapsed=[0.,0.]
    if state.exists():
        old=torch.load(state,map_location='cpu',weights_only=True)
        if old['meta']!=meta:raise ValueError('checkpoint mismatch')
        history=old['history'];elapsed=old['elapsed']
        best=old['best'];rand.set_state(old['random'])
        net.load_state_dict(old['weights']);optimizer.load_state_dict(old['optim'])
        print('resume',source,seed,len(history),flush=True)
    else:store(path/'initial.safetensors',net.state_dict(),meta)
    for epoch in range(len(history),args.epochs):
        net.train()
        total=0.
        for batch in torch.randperm(len(l),generator=rand).split(args.batch):
            objective=loss(net,x,y,l[batch],r[batch],source)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            total+=float(objective.detach())*len(batch)
        val=evaluate(net.eval(),batches['dev'])['model']
        entry=dict(epoch=epoch+1,loss=round(total/len(l),6),dev=val,
                   cpu=round(time.process_time()-t+elapsed[0],5),wall=round(time.monotonic()-w+elapsed[1],5))
        history.append(entry)
        score=val['absolute']
        if score<best:
            store(path/'best.safetensors',net.state_dict(),{**meta,'epoch':epoch+1})
            best=score
        raw=dict(weights=net.state_dict(),optim=optimizer.state_dict(),meta=meta,random=rand.get_state(),
                 best=best,history=history,elapsed=[entry['cpu'],entry['wall']])
        torch.save(raw,path/'checkpoint.part')
        (path/'checkpoint.part').replace(state)
        if epoch%4==0 or epoch==args.epochs-1:print(source,seed,entry,flush=True)
        if args.until and epoch+1>=args.until:return
    store(path/'final.safetensors',net.state_dict(),{**meta,'epoch':args.epochs})
    bestnet=Duel(path/'best.safetensors').net
    report=dict(config=meta,fit_pairs=len(l),fit_signals=len(x),history=history,setup_cpu=setup_cpu,
                dev=evaluate(bestnet,batches['dev']),mixed=evaluate(bestnet,batches['mixed']),
                int8=evaluate(quantize_model(bestnet),batches['mixed']),
                best=read(path/'best.safetensors')[0]['epoch'],
                cpu=round(time.process_time()-t+elapsed[0],5),wall=round(time.monotonic()-w+elapsed[1],5),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (path/'results.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print('mixed',seed,source,report['mixed'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('input','out'):p.add_argument(name,type=Path)
    for k,v in [('epochs',18),('width',48),('stop',600),('batch',1024),('until',0)]:
        p.add_argument('--'+k,default=v,type=int)
    p.add_argument('--lr',default=.002,type=float)
    p.add_argument('--seeds',type=int,nargs='+',default=[731,291,503])
    p.add_argument('--modes',choices=['cone','circuit','value'],nargs='+',default=['cone','circuit','value'])
    args=p.parse_args()
    torch.set_num_threads(1)
    t=time.process_time()
    batches,digest=dataset(args.input,args.stop)
    setup_time=round(time.process_time()-t,4)
    print('loaded',digest,{k:len(v[2]) for k,v in batches.items()},'cpu',setup_time,flush=True)
    for seed in args.seeds:
        for source in args.modes:train(args,batches,digest,seed,source,setup_time)

