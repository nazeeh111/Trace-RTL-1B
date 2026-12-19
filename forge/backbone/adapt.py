"""Train a final-MLP low-rank update on real EDA costs and within-function preferences."""
from cache import *

def read(folder):
    with safe_open(folder/'model.safetensors',framework='pt',device='cpu') as f:
        return f.get_tensor('model.norm.weight').float()

class Value(torch.nn.Module):
    def __init__(self,mode,mu,sd,end,r=12):
        super().__init__()
        nn=torch.nn
        self.mode=mode
        self.register_buffer('mean',mu);self.register_buffer('std',sd)
        self.register_buffer('end',end)
        if mode in ('lora','joint'):
            self.a=nn.Linear(5632,r,bias=False)
            self.b=nn.Linear(r,2048,bias=False)
            nn.init.zeros_(self.b.weight)
        if mode in ('lora','joint','probe'):
            self.readout=nn.Parameter(torch.zeros(2,2048))
            self.bias=nn.Parameter(torch.zeros(2))
        if mode in ('joint','graph'):
            self.mlp=nn.Sequential(nn.Linear(len(mu),96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
        if mode=='ridge':self.lin=nn.Linear(len(mu),2)
        if mode=='tokens':
            self.raw=nn.Sequential(nn.Linear(16*20,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,2))

    def forward(self,x,z,u,tokens=None):
        y=torch.zeros_like(x[:,:2])
        if self.mode in ('joint','graph','ridge'):
            xx=((x-self.mean)/self.std).clamp(-6,6)
            y=self.lin(xx) if self.mode=='ridge' else self.mlp(xx)
        if self.mode=='tokens':
            y=self.raw(tokens.flatten(1))
        if self.mode in ('joint','lora','probe'):
            if self.mode!='probe':z=z+self.b(self.a(u))
            h=norm(z,self.end)
            y=y+(F.dropout(h,.1,self.training)*self.readout[None]).sum(-1)*.1+self.bias
        return y

def priors(base):
    return torch.stack([base[:,0],base[:,1]**.75*.09],-1)

def targets(vals,base):
    return (vals.clamp_min(.001)/priors(base)).log()*torch.tensor([4.,2.])
def estimates(y,base):
    return torch.exp(y/torch.tensor([4.,2.]))*priors(base)

def unpack_data(path,stop):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    rows=db.execute('SELECT seed,split,area,slack,features,base,ctx,digest FROM records WHERE seed<? ORDER BY seed,digest',(stop,)).fetchall()
    db.close()
    groups=np.array([r[0] for r in rows])
    split=np.array([r[1] for r in rows])
    vals=torch.tensor([[r[2],1.8-r[3] if r[3]!=None else -1.] for r in rows])
    x,base=[torch.from_numpy(np.stack([np.frombuffer(r[j],np.float32) for r in rows])) for j in [4,5]]
    z,u=[torch.from_numpy(np.stack(a)) for a in zip(*(unpack(r[6]) for r in rows))]
    digests=[r[7] for r in rows]
    return (x,z,u),base,vals,groups,split,digests

def indices(groups,keep):
    # Complete logic tasks stay intact. Pairs are sampled inside each minigroup.
    return [torch.from_numpy(np.flatnonzero(groups==g)) for g in np.unique(groups[keep])]
def objective(pred,ref,signature,valid,relative):
    present=(signature[:,None]==signature[None,:])
    pairweight=present*(~torch.eye(len(pred),dtype=torch.bool))
    err=pred-ref
    a=(F.smooth_l1_loss(pred,ref,reduction='none',beta=.3)*valid).sum(0)/valid.sum(0).clamp_min(1)
    if not relative:return a[0]+.4*a[1]
    ok=pairweight[:,:,None]*valid[:,None]*valid[None,:]
    b=(F.smooth_l1_loss(err[None,:]-err[:,None],torch.zeros_like(ok,dtype=torch.float32),reduction='none',beta=.18)*ok).sum((0,1))/ok.sum((0,1)).clamp_min(1)
    return a[0]+.4*a[1]+3*b[0]+b[1]

@torch.no_grad()
def metrics(vals,pred,sets):
    vs,ps=vals.numpy(),pred.numpy()
    sel=np.concatenate([i.numpy() for i in sets])
    relative=np.abs(ps[sel]/vs[sel].clip(.00001)-1)
    within=vs[sel,1]>0
    pairs=correct=0;loss=[];best=0
    for t in sets:
        ids=t.numpy()
        area=vs[ids,0]
        if len(ids)<2 or np.ptp(area)<=.01:continue
        y=ps[ids,0]
        mask=(area[:,None]-area[None,:]>.01*area.mean())
        correct+=np.count_nonzero(mask&(y[:,None]>y[None,:]));pairs+=np.count_nonzero(mask)
        picked=area[y.argmin()];loss.append(float(picked/area.min()-1))
        best+=int(picked<=area.min()+.001)
    return dict(n=len(sel),active_groups=len(loss),mae_area=float(relative[:,0].mean()),
                mae_delay=float(relative[within,1].mean()) if within.any() else None,
                pairs=int(pairs),pair_acc=correct/max(1,pairs),wins=best,regret=float(np.mean(loss)) if loss else None)

def train(args):
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    begin=time.monotonic();cpu=time.process_time()
    data,base,vals,groups,split,digests=unpack_data(args.input,args.stop)
    x,z,u=data
    train=(split=='train')&((groups//10)%7!=0)
    inner=(split=='train')&(~train)
    external=split=='validation'
    batches=indices(groups,train);valid=indices(groups,inner);out=indices(groups,external)
    if min(len(batches),len(valid),len(out))<1:raise ValueError('empty split')
    ids=torch.tensor(groups)
    label=targets(vals,base)
    mask=vals>0
    mu=x[train].mean(0);sd=x[train].std(0).clamp_min(.02)
    end=read(args.folder)
    sets=dict(train=batches,inner=valid,mixed=out)
    print('rows, roots, by split',len(vals),len(set(groups)),{k:len(v) for k,v in sets.items()},flush=True)
    models=args.models.split(',')
    for mode in models:
        model=Value(mode,mu,sd,end,args.rank)
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.02)
        hist=[];netpath=args.out/(mode+'.pt')
        seed=args.seed
        rng=np.random.default_rng(seed)
        best=1e20;step=0
        before=time.process_time()
        def report(tag,value):
            print(tag,json.dumps(value),flush=True)
        for epoch in range(args.epochs):
            model.train();losses=[]
            order=rng.permutation(len(batches))
            for k in range(0,len(order),args.tasks):
                ix=torch.cat([batches[i] for i in order[k:k+args.tasks]])
                optimizer.zero_grad(set_to_none=True)
                l=objective(model(x[ix],z[ix],u[ix]),label[ix],ids[ix],mask[ix],not args.absolute)
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                optimizer.step()
                losses.append(float(l.detach()));step+=1
            model.eval()
            with torch.no_grad():
                valpred=estimates(model(*data),base)
                row=metrics(vals,valpred,valid)
            hist.append(dict(epoch=epoch,loss=np.mean(losses),**row))
            score=(row['regret'] or 0)+.2*row['mae_area']+.1*(row['mae_delay'] or 0)
            if score<best:
                best=score
                tmp=netpath.with_suffix('.tmp')
                torch.save(dict(mode=mode,rank=args.rank,epoch=epoch,state=model.state_dict(),digest=sha(''.join(digests).encode())),tmp)
                tmp.replace(netpath)
            if epoch%10==0:report(mode,hist[-1])
        chk=torch.load(netpath,weights_only=True)
        model.load_state_dict(chk['state']);model.eval()
        with torch.no_grad():pred=estimates(model(*data),base)
        res=dict(mode=mode,best_epoch=chk['epoch'],n=sum(t.numel() for t in model.parameters()),
                 evaluation={k:metrics(vals,pred,v) for k,v in sets.items()},proxy=metrics(vals,priors(base),out),
                 cpu=time.process_time()-before,history=hist)
        report(mode+' test',res['evaluation']['mixed'])
        netpath.with_suffix('.json').write_text(json.dumps(res,indent=2)+'\n')
    report('cost',dict(cpu=time.process_time()-cpu,wall=time.monotonic()-begin,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['input','folder','out']:p.add_argument(k,type=Path)
    p.add_argument('--models',default='ridge,graph,probe,lora,joint')
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--tasks',type=int,default=16)
    p.add_argument('--stop',type=int,default=5400)
    p.add_argument('--seed',type=int,default=317)
    p.add_argument('--rank',type=int,default=12)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--absolute',action='store_true')
    train(p.parse_args())
