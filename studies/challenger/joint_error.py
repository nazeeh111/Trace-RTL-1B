"""A learned conditional distribution over equivalent implementations.

Each circuit contributes two locations, noise floors and low-rank error
vectors. Optimize the joint likelihood of entire observed parent panels
over both area and delay simultaneously. An unexpected area can change a
delay estimate for another circuit. With one or two reports use Gaussian
conditioning on the actual reports from this method alone.
The model gets graph features, never the decoder, candidate slot,
program identity, opcode family or parent index.
"""
from surrogate import (Path,sha,require,cpu,resource,np,torch,argparse,math,Panel,
    load,options,signature,code as base,store,tensors,nn,F,random,deepcopy,reshape,
    transforms,fit_scale,normalize,FACTORS,SIZE,evaluate,score,restore as basic)


def code():return sha(Path(__file__).read_bytes()+base().encode())


class Joint(nn.Module):
    def __init__(self,mode='statistics',width=48,rank=6):
        super().__init__()
        require(mode in ('aig','statistics','joint') and 8<=width<=160 and 1<=rank<=20,
                'unknown architecture')
        self.cfg=dict(mode=mode,width=width,rank=rank)
        self.mode,self.rank=mode,rank
        n=transforms(torch.zeros((1,SIZE+12)),mode).size(1)
        self.register_buffer('mean',torch.zeros(n))
        self.register_buffer('std',torch.ones(n))
        self.register_buffer('adjust',torch.ones(2))
        self.register_buffer('factors',torch.tensor(FACTORS))
        self.initial=nn.Sequential(nn.Linear(n,width),nn.LayerNorm(width),nn.SiLU())
        self.layer=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Dropout(.11),nn.Linear(width,width))
        self.out=nn.Sequential(nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,2*(2+rank)))
        self.out[-1].bias.data.zero_()

    def scale(self,x):
        self.mean,self.std=fit_scale(transforms(x,self.mode))

    def terms(self,x):
        h=self.initial(normalize(transforms(x,self.mode),self.mean,self.std))
        y=self.out(h+self.layer(h)).view(len(x),2,2+self.rank)
        m=x[:,:2].log()+self.factors*y[:,:,0]
        floor=(F.softplus(y[:,:,1])+.16)*self.factors*self.adjust
        # A bounded low-rank term guards conditioning on unfamiliar circuits.
        factor=(self.factors*self.adjust)[None,:,None]
        u=1.4*y[:,:,2:].tanh()*factor/math.sqrt(self.rank)
        return m,floor,u

    def forward(self,x):
        m,d,u=self.terms(x)
        return m,(d.square()+u.square().sum(2)).sqrt()

    def panels(self,x):
        n,k=x.shape[:2]
        m,d,u=self.terms(x.flatten(0,1))
        u=u.view(n,2*k,self.rank)
        d=d.view(n,2*k)
        cov=torch.diag_embed(d.square())+u@u.transpose(-1,-2)
        return m.view(n,k,2),cov


def groups(panels):
    x,y=reshape(panels)
    q=len(panels)
    require(len({len(v.hashes) for v in panels})==1,'equal panel size')
    return x.view(q,-1,x.size(1)),y.view(q,-1,2)


def loss(net,x,y):
    m,cov=net.panels(x)
    err=y.log()-m
    scale=net.factors[None,None,:]
    t=err/scale
    relative=t-t.mean(1,keepdim=True)
    robust=F.smooth_l1_loss(t,torch.zeros_like(t),beta=.9)
    centered=F.smooth_l1_loss(relative,torch.zeros_like(relative),beta=.45)
    l=torch.linalg.cholesky(cov)
    z=torch.linalg.solve_triangular(l,err.flatten(1)[...,None],upper=False).squeeze(-1)
    nll=(.5*z.square()+l.diagonal(dim1=-2,dim2=-1).log()).mean()
    std=cov.diagonal(dim1=-2,dim2=-1).sqrt().view_as(m)
    p=(math.log(2.)-m[:,:,1])/std[:,:,1]
    safe=F.binary_cross_entropy_with_logits(1.6*p,(y[:,:,1]<=2.).float())
    return robust+1.15*centered+.14*safe,nll


def geometry(nets,x):
    """Moment-match a mixture of joint distributions."""
    with torch.no_grad():
        records=[net.panels(x[None]) for net in nets]
        m,c=[torch.stack(t).squeeze(1).double() for t in zip(*records,strict=True)]
        avg=m.mean(0)
        displacement=(m-avg).flatten(1)
        cov=(c+displacement[...,None]*displacement[:,None,:]).mean(0)
    return avg.numpy(),cov.numpy()


def conditional_scores(net,dev):
    """Validate Gaussian conditioning on first 1 and 2 labels per panel."""
    x,y=dev
    net.eval()
    with torch.no_grad():
        m,c=net.panels(x)
        delta=(y.log()-m).flatten(1)
        receipt=[]
        for k in (0,1,2):
            start=2*k
            rest=delta[:,start:]
            cov=c[:,start:,start:]
            if k:
                b=c[:,start:,:start]
                w=torch.linalg.solve(c[:,:start,:start],b.transpose(-1,-2))
                cov=cov-b@w
                rest=rest-(delta[:,:start].unsqueeze(-2)@w).squeeze(-2)
            sig=cov.diagonal(dim1=-2,dim2=-1).sqrt()
            score=(.5*(rest/sig).square()+sig.log()).reshape(-1,2).mean(0)
            mae=rest.abs().reshape(-1,2).mean(0)
            receipt.append(dict(reports=k,mean_abs_log=mae.tolist(),loss=score.tolist()))
    return receipt


def fit(a,panels,tuning,seed):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    x,y=groups(panels)
    v,w=groups(tuning)
    if a.shuffle:
        torch.manual_seed(seed+1)
        y=torch.stack([row[torch.randperm(len(row))] for row in y])
    net=Joint(a.mode,a.width,a.rank)
    net.scale(x.flatten(0,1))
    trainer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.04)
    clock=cpu()
    best=1.e10
    selected=None
    chosen=0
    for step in range(a.epochs):
        net.train()
        for group in trainer.param_groups:
            group['lr']=a.lr*(.1+.9*math.cos(math.pi*step/(2*a.epochs))**2)
        order=list(range(len(x)))
        rng.shuffle(order)
        for j in range(0,len(order),a.batch):
            take=order[j:j+a.batch]
            trainer.zero_grad(set_to_none=True)
            base_loss,nll=loss(net,x[take],y[take])
            objective=base_loss+(.06 if step<3 else .45)*nll
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            trainer.step()
        net.eval()
        with torch.no_grad():
            valid,nll=loss(net,v,w)
            value=float(nll+.55*valid)
        if value<best and step>=min(3,a.epochs-1):
            best=value
            chosen=step+1
            selected=deepcopy(net)
        if step<2 or (step+1)%10==0:
            print(seed,step+1,value,chosen,round(cpu()-clock,3),flush=True)
    return selected,dict(epoch=chosen,score=best)


def restore(path):
    meta,state=tensors(path)
    if meta['type']!='Joint':return basic(path)
    require(meta['engine']==code(),'joint model version')
    model=Joint(**meta['cfg'])
    require(all(torch.isfinite(v).all() for v in state.values()),'invalid weights')
    model.load_state_dict(state,strict=True)
    require((model.std>0).all() and (model.adjust>0).all(),'invalid scales')
    return model.eval(),meta


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    require(not a.legacy,'joint fits only fresh observations')
    fit_rows,dev_rows=load(a)
    require(len(fit_rows)==a.limit and len(dev_rows)==a.dev_limit,'incomplete observations')
    a.out.mkdir(exist_ok=True,parents=True)
    v,w=reshape(dev_rows)
    for seed in a.seeds:
        config=dict(seed=seed,shuffle=a.shuffle,mode=a.mode,lr=a.lr,epochs=a.epochs,batch=a.batch,
             fit=signature(fit_rows),dev=signature(dev_rows),fit_parents=len(fit_rows),dev_parents=len(dev_rows))
        net,choice=fit(a,fit_rows,dev_rows,seed)
        before=evaluate(net,(v,w))
        net.adjust=torch.tensor(before['normalized']).clamp(.65,1.8)
        results=dict(config=config,choice=choice,train=evaluate(net,reshape(fit_rows)),
                     dev=evaluate(net,(v,w)),conditional=conditional_scores(net,groups(dev_rows)))
        out=a.out/(a.label+'-'+str(seed)+'.safetensors')
        h=store(out,net.state_dict(),dict(engine=code(),type='Joint',cfg=net.cfg,data=results))
        restored,meta=restore(out)
        with torch.no_grad():
            require(all(torch.equal(x,y) for x,y in zip(net.terms(v),restored.terms(v),strict=True)),
                    'joint model reload')
        print(out.name,h,results,round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('aig','statistics','joint'),default='statistics')
    p.add_argument('--label',default='joint')
    p.add_argument('--shuffle',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=[5171,6513,3571])
    p.add_argument('--lr',type=float,default=.003)
    for k,v in dict(width=48,rank=6,epochs=38,batch=16).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

