"""Learn area and timing corrections within families of equivalent circuits.

Compact models see only graph and approximate cover features. Losses
use full-graph measurement errors and within-parent differences. The
variance head uses the same measurements. A ridge fit, an input-only
control, a kernel method, and shuffled-label fits can use exactly the
same parent panels.
"""
from potential_cost import (HERE,ROOT,Path,sha,raw,require,parents,cpu,resource,Counter,
    json,np,os,torch,argparse,math,Panel,feature,load,options,clean,controls,scale,
    AIG,GLOBAL,SIZE,FIELD,STRIDE,NAMES,signature,code as encoding)
from package import store, read as tensors
from torch import nn
from torch.nn import functional as F
import random
from copy import deepcopy


def code():
    return sha(Path(__file__).read_bytes()+encoding().encode())


FACTORS=(.06,.15)
SIGMA=(.50,.48)


def attach(x):
    return np.hstack([scale(x),clean(x),controls(x)])


def reshape(panels):
    rows=np.concatenate([r.x for r in panels])
    goals=np.concatenate([r.y for r in panels])
    return torch.from_numpy(attach(rows)).float(),torch.from_numpy(goals).float()


def transforms(x,mode):
    z=x[:,2:SIZE+2]
    if mode=='aig':return z[:,:AIG]
    if mode=='cuts':return torch.cat((z[:,:4],z[:,AIG:]),1)
    if mode=='affine':return x[:,SIZE+2:].log()
    if mode=='statistics':return z[:,:GLOBAL]
    return z


def fit_scale(x):
    return x.mean(0),x.std(0,unbiased=False).clamp_min(.0003)


def normalize(x,mean,std):
    return ((x-mean)/std).clamp(-5.,5.)


def dist2(a,b):
    return (a.square().sum(1,keepdim=True)+b.square().sum(1)[None]-2*a@b.T).clamp_min(0.)


class Ridge(nn.Module):
    def __init__(self,width,size=0,mode='linear',gamma=1.):
        super().__init__()
        require(mode in ('affine','linear','kernel','statistics') and 0<=size<14000
                and 1<=width<=SIZE and 0<gamma<100,'invalid ridge geometry')
        self.cfg=dict(width=width,size=size,mode=mode,gamma=gamma)
        self.mode=mode
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('std',torch.ones(width))
        self.register_buffer('query',torch.empty(size,width))
        self.register_buffer('coeff',torch.zeros(size if size else width,2))
        self.register_buffer('bias',torch.zeros(2))
        self.register_buffer('sigma',torch.tensor(FACTORS))
        self.register_buffer('adjust',torch.ones(2))

    def basis(self,x):
        if self.mode=='kernel':
            return torch.exp(-self.cfg['gamma']*dist2(x,self.query)/x.size(1))
        return x

    def forward(self,x):
        z=normalize(transforms(x,self.mode),self.mean,self.std)
        y=x[:,:2].log()+self.bias+self.basis(z)@self.coeff
        return y,(self.sigma*self.adjust)[None,:].expand_as(y)

    @classmethod
    def solve(cls,x,y,mode,lambdas,gamma):
        z=transforms(x,mode)
        net=cls(z.size(1),len(x) if mode=='kernel' else 0,mode,gamma)
        net.mean,net.std=fit_scale(z)
        z=normalize(z,net.mean,net.std)
        err=y.log()-x[:,:2].log()
        net.bias=err.mean(0)
        residual=err-net.bias
        if mode=='kernel':
            net.query=z.contiguous()
            left=net.basis(z).double()
            right=residual.double()
        else:
            a=z.double()
            left=a.T@a
            right=a.T@residual.double()
        eye=torch.eye(len(left),dtype=left.dtype)
        for lam in lambdas:
            # solve returns column-major weights. Keep the GEMM order
            # identical to a row-major safetensors round trip.
            net.coeff=torch.linalg.solve(left+lam*eye,right).float().contiguous()
            yield net,lam


class Predictor(nn.Module):
    def __init__(self,mode='joint',width=48):
        super().__init__()
        require(mode in ('aig','cuts','joint') and 8<=width<=256,'predictor dimensions')
        self.cfg=dict(mode=mode,width=width)
        self.mode=mode
        dim=transforms(torch.zeros(1,SIZE+12),mode).size(1)
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('std',torch.ones(dim))
        self.register_buffer('adjust',torch.ones(2))
        self.register_buffer('factors',torch.tensor(FACTORS))
        self.register_buffer('floor',torch.tensor((.25,.26)))
        self.incoming=nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.SiLU())
        self.detail=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Dropout(.08),nn.Linear(width,width))
        self.response=nn.Sequential(nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,4))
        self.response[-1].bias.data.zero_()

    def prepare(self,x):
        self.mean,self.std=fit_scale(transforms(x,self.mode))

    def forward(self,x):
        z=self.incoming(normalize(transforms(x,self.mode),self.mean,self.std))
        a,b=self.response(z+self.detail(z)).chunk(2,dim=1)
        center=x[:,:2].log()+a*self.factors
        sigma=(F.softplus(b)+self.floor)*self.factors
        return center,sigma*self.adjust


def score(m,s,y):
    scaled=(y.log()-m)/y.new_tensor(FACTORS)
    residual=(y.log()-m)/s
    return float(.5*scaled.abs().mean()+.5*(.5*residual.square()+s.log()).mean())


def rank_loss(x,y,net,group,n,warm):
    """Every ordered pair of different measured programs in a parent."""
    m,s=net(x)
    r=(m-y.log())/y.new_tensor(FACTORS)
    within=r.new_zeros(n,2).index_add_(0,group,r)
    counts=torch.bincount(group,minlength=n).float().clamp_min(1)
    centered=r-(within/counts[:,None])[group]
    global_err=F.smooth_l1_loss(r,torch.zeros_like(r),beta=.8)
    relative=F.smooth_l1_loss(centered,torch.zeros_like(r),beta=.5)
    nll=.5*((y.log()-m)/s).square()+s.log()
    timely=(math.log(2.)-m[:,1])/s[:,1]
    soft=F.binary_cross_entropy_with_logits(1.6*timely,(y[:,1]<=2.).float())
    loss=global_err+1.15*relative+.20*soft
    if not warm:loss=loss+.32*nll.mean()
    return loss


def group_rows(panels):
    ids=np.repeat(np.arange(len(panels)),[len(q.x) for q in panels])
    return [np.flatnonzero(ids==i) for i in range(len(panels))]


def scramble(goals,groups,seed):
    rng=np.random.default_rng(seed)
    alt=goals.clone()
    for ix in groups:
        alt[ix]=goals[rng.permutation(ix)]
    return alt


def fit_net(a,panels,fit,development):
    x,y=fit
    groups=group_rows(panels)
    rng=random.Random(a.seed)
    torch.manual_seed(a.seed)
    net=Predictor(a.mode,a.width)
    net.prepare(x)
    trainer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.04)
    if a.shuffle:y=scramble(y,groups,a.seed)
    clock=cpu()
    best=1.e10
    selected=None
    chosen=0
    for step in range(a.epochs):
        net.train()
        for g in trainer.param_groups:
            g['lr']=a.lr*(.1+.9*math.cos(math.pi*step/(2*a.epochs))**2)
        order=list(range(len(panels)))
        rng.shuffle(order)
        for j in range(0,len(order),a.batch):
            selected_rows=[groups[i] for i in order[j:j+a.batch]]
            rows=torch.from_numpy(np.concatenate(selected_rows))
            parent=torch.from_numpy(np.repeat(np.arange(len(selected_rows)),list(map(len,selected_rows))))
            trainer.zero_grad(set_to_none=True)
            loss=rank_loss(x[rows],y[rows],net,parent,len(selected_rows),step<4)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            trainer.step()
        net.eval()
        with torch.no_grad():
            v,w=development
            mu,sd=net(v)
            val=score(mu,sd,w)
        if val<best and step>=min(3,a.epochs-1):
            best=val
            selected=deepcopy(net)
            chosen=step+1
        if step<2 or (step+1)%10==0:
            print(step+1,val,chosen,round(cpu()-clock,3),flush=True)
    return selected,dict(epoch=chosen,score=best)


def fit_ridge(a,fit,development):
    x,y=fit
    v,w=development
    best=1.e10
    if a.mode=='kernel':
        lam=[.01,.06,.3]
        gamma=[.18,.65,2.]
    elif a.mode=='affine':
        lam=[.5,5.,50.,250.]
        gamma=[1.]
    else:
        lam=[30.,150.,650.,2400.,9000.]
        gamma=[1.]
    for g in gamma:
        for net,l in Ridge.solve(x,y,a.mode,lam,g):
            mu,sd=net(v)
            val=score(mu,sd,w)
            print(a.mode,l,g,round(val,5),flush=True)
            if val<best:
                best=val
                chosen=deepcopy(net)
                receipt=dict(score=best,penalty=l,gamma=g)
    return chosen,receipt


def evaluate(model,group):
    x,y=group
    model.eval()
    with torch.no_grad():
        m,s=model(x)
        rel=(m.exp()/y-1).abs()
        margin=m[:,1].exp()-y[:,1]
        good=(m[:,1]<=math.log(2.))==(y[:,1]<=2.)
        loss=score(m,s,y)
        corr=((m-y.log())/s).square().mean(0).sqrt()
    return dict(area=float(rel[:,0].mean()),delay=float(margin.abs().mean()),
        on_time=float(good.float().mean()),rows=len(x),score=loss,normalized=corr.tolist())


def write(path,net,settings):
    require(torch.isfinite(net.adjust).all(),'calibration')
    return store(path,net.state_dict(),dict(engine=code(),type=type(net).__name__,cfg=net.cfg,data=settings))


def restore(path):
    meta,state=tensors(path)
    require(meta['engine']==code() and meta['type'] in ('Ridge','Predictor'),'foreign checkpoint')
    model={'Ridge':Ridge,'Predictor':Predictor}[meta['type']](**meta['cfg'])
    require(all(torch.isfinite(v).all() for v in state.values()),'invalid weights')
    model.load_state_dict(state,strict=True)
    require((model.std>0).all() and (model.adjust>0).all(),'invalid scales')
    return model.eval(),meta


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin=cpu()
    fitting,tuning=load(a)
    if a.complete:
        require(len([v for v in fitting if v.row])>=a.complete,'fitting data incomplete')
    config=dict(seed=a.seed,shuffle=a.shuffle,mode=a.mode,lr=a.lr,epochs=a.epochs,
          batch=a.batch,fit=signature(fitting),dev=signature(tuning),history=a.signal if a.legacy else None,
          fit_parents=len({v.parent for v in fitting}),dev_parents=len(tuning))
    train,dev=reshape(fitting),reshape(tuning)
    print(a.mode,config,train[0].shape,dev[0].shape,round(cpu()-begin,3),flush=True)
    if a.mode in ('joint','cuts','aig'):
        model,select=fit_net(a,fitting,train,dev)
    else:
        require(not a.shuffle,'shuffle neural ablation')
        model,select=fit_ridge(a,train,dev)
    before=evaluate(model,dev)
    model.adjust=torch.tensor(before['normalized']).clamp(.65,1.8)
    results=dict(config=config,choice=select,train=evaluate(model,train),dev=evaluate(model,dev))
    h=write(a.out,model,results)
    check,info=restore(a.out)
    v=dev[0]
    with torch.no_grad():
        require(all(torch.equal(x,y) for x,y in zip(model(v),check(v),strict=True)),'reload changed policy')
    print(a.out.name,h,results,round(cpu()-begin,3),resource.getrusage(0).ru_maxrss,flush=True)


def settings(p):
    options(p)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('joint','cuts','aig','linear','affine','statistics','kernel'),default='joint')
    p.add_argument('--shuffle',action='store_true')
    p.add_argument('--lr',type=float,default=.004)
    for k,v in dict(seed=5171,width=48,epochs=44,batch=16,complete=0).items():
        p.add_argument('--'+k,type=int,default=v)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    run(p.parse_args())

