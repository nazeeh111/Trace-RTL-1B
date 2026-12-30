"""Fit a directional response to an already implemented circuit.

One directed training pair has observables (source graph, target graph,
two source errors). The two target errors supply the label. Base errors
on fitting parents always come from a fold excluding the entire parent.
Pair features include exact common AIG cones, including critical cones.
"""
from surrogate import (Path,sha,raw,require,cpu,np,torch,argparse,math,Ridge,nn,F,
    deepcopy,fit_scale,normalize,reshape,clean,controls,GLOBAL,AIG,FIELD,
    options,load,signature,store,tensors,restore,code as first)
from cohort import db_open,decode
from dataclasses import dataclass
import gc


SEEDS=(823,2213,4603)
PRIOR=('linear','statistics','kernel')
SIGMA=(.05,.09)


def code():return sha(Path(__file__).read_bytes()+first().encode())


def cone_sets(g,table):
    """Intern signed fanins across a parent. Node order is immaterial."""
    n=g.n+1
    names=[2*j for j in range(n)]
    depths=[0]*n
    fanout=[0]*len(g.gates)
    for left,right in g.gates[n:]:
        a,b=left>>1,right>>1
        fanout[a]+=1
        fanout[b]+=1
        l,r=names[a]^(left&1),names[b]^(right&1)
        pair=(l,r) if l<=r else (r,l)
        names.append(table.setdefault(pair,2*(n+len(table))))
        depths.append(1+max(depths[a],depths[b]))
    height=[-1]*len(g.gates)
    top=max(depths[v>>1] for v in g.out)
    for v in g.out:height[v>>1]=0
    for j in range(len(names)-1,n-1,-1):
        if height[j]<0:continue
        for v in g.gates[j]:
            k=v>>1
            height[k]=max(height[k],height[j]+1)
    ids=range(n,len(names))
    return (set(names[n:]),
            {names[j] for j in ids if height[j]>=0 and depths[j]+height[j]>=.9*top},
            {names[j] for j in ids if fanout[j]>=3},
            {names[j] for j in ids if depths[j]<=4},
            {names[j] for j in ids if 0<=height[j]<=3})


def sharing(graphs):
    table={}
    require(len({g.n for g in graphs})==1,'different input ordering')
    index=[cone_sets(g,table) for g in graphs]
    n=len(graphs)
    out=np.empty((n,n,15),dtype=np.float32)
    for i,a in enumerate(index):
        for j in range(i+1):
            for k,(left,right) in enumerate(zip(a,index[j],strict=True)):
                common=len(left&right)
                p=common/max(len(left),1)
                q=common/max(len(right),1)
                overlap=common/max(len(left)+len(right)-common,1)
                out[i,j,3*k:3*k+3]=(p,q,overlap)
                out[j,i,3*k:3*k+3]=(q,p,overlap)
    require(np.all((0<=out)&(out<=1)),'invalid overlap')
    return out


def features(x,guesses,graphs):
    """Keep the directed source and target features in a defined order."""
    n=len(graphs)
    require(guesses.shape==(n,3,2) and len(x)==n,'panel dimensions')
    z=clean(x)
    center=guesses.mean(1)
    cost=controls(x)[:,4:].reshape(n,3,2)
    node=np.column_stack((z[:,:4],z[:,AIG+FIELD:AIG+2*FIELD],center,
             (guesses-center[:,None]).reshape(n,-1),(np.log(cost)-center[:,None]).reshape(n,-1)))
    left=np.broadcast_to(node[:,None],(n,n,node.shape[1]))
    parts=[left,left.swapaxes(0,1),np.abs(left-left.swapaxes(0,1)),sharing(graphs)]
    for lo,hi in ((4,AIG),(AIG,GLOBAL),(GLOBAL,z.shape[1])):
        region=z[:,lo:hi].astype(np.float64)
        diff=(region-region.mean(0))/region.std(0).clip(.001)
        gram=diff@diff.T/diff.shape[1]
        diag=gram.diagonal()
        distance=np.sqrt((diag[:,None]+diag[None,:]-2*gram).clip(0))
        parts.append(distance[:,:,None])
    field=np.concatenate(parts,axis=-1).astype(np.float32)
    require(np.isfinite(field).all(),'nonfinite pair descriptor')
    return field,center.astype(np.float32)


def base(folder):
    nets={}
    identity={}
    choices={}
    for k in PRIOR:
        path=folder/(k+'.safetensors')
        nets[k],meta=restore(path)
        identity[k]=sha(path.read_bytes())
        choices[k]=meta['data']['choice']
    return nets,identity,choices


def guesses(rows,nets,choices,exclude=False):
    predictions=np.zeros((len(rows),len(rows[0].x),3,2),np.float32)
    folds=4 if exclude else 1
    for fold in range(folds):
        held=[i for i in range(len(rows)) if i%folds==fold]
        test,_=reshape([rows[i] for i in held])
        if exclude:fit=reshape([r for i,r in enumerate(rows) if i%folds!=fold])
        for j,k in enumerate(PRIOR):
            model=nets[k]
            if exclude:
                cfg=choices[k]
                model,_=next(Ridge.solve(*fit,k,[cfg['penalty']],cfg['gamma']))
            with torch.no_grad():pred=model(test)[0].numpy()
            predictions[held,:,j,:]=pred.reshape(len(held),-1,2)
    return predictions


@dataclass
class Data:
    x:torch.Tensor
    center:torch.Tensor
    labels:torch.Tensor
    residual:torch.Tensor

    def select(self,index):
        return Data(*(getattr(self,key)[index] for key in self.__annotations__))


def prepare(path,rows,priors):
    db=db_open(path)
    fields=[]
    for r,forecasts in zip(rows,priors,strict=True):
        graphs=[]
        for h in r.hashes:
            item=db.execute('select g from graphs where h=?',(h,)).fetchone()
            graphs.append(decode(item[0],h))
        fields.append(features(r.x,forecasts,graphs))
    db.close()
    x,center=[torch.from_numpy(np.stack(col)).float() for col in zip(*fields,strict=True)]
    labels=torch.from_numpy(np.stack([r.y for r in rows])).float()
    residual=(labels.log()-center)/torch.tensor(SIGMA)
    return Data(x,center,labels,residual)


def exchange(data,rows,seed):
    rng=np.random.default_rng(seed)
    index=np.arange(len(rows))
    width=np.asarray([v.row['width'] for v in rows])
    for w in set(width):
        group=np.flatnonzero(width==w)
        require(len(group)>1,'cannot derange width')
        rng.shuffle(group)
        index[group]=np.roll(group,1)
    require((index!=np.arange(len(rows))).all() and (width[index]==width).all(),'bad permutation')
    return Data(data.x,data.center,data.labels,data.residual[index])


class Switch(nn.Module):
    def __init__(self,size,width=48):
        super().__init__()
        require(0<size<=256 and 0<=width<=128,'unsupported predictor')
        self.cfg=dict(size=size,width=width)
        self.register_buffer('mean',torch.zeros(size))
        self.register_buffer('std',torch.ones(size))
        if width:
            self.head=nn.Sequential(nn.Linear(size,width),nn.LayerNorm(width),nn.SiLU(),
                nn.Dropout(.09),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,8))
            nn.init.normal_(self.head[-1].weight,std=.025)
            nn.init.zeros_(self.head[-1].bias)
            self.head[-1].bias.data[2]=self.head[-1].bias.data[5]=.15
        else:self.head=nn.Linear(size,8)

    def scale(self,data):
        n=data.x.size(1)
        mask=~torch.eye(n,dtype=torch.bool)
        self.mean,self.std=fit_scale(data.x[:,mask].flatten(0,1))

    def forward(self,x,anchor,mode=1.):
        m=self.head(normalize(x,self.mean,self.std))
        shift=m[...,:2]
        feedback=m[...,2:6].reshape(*m.shape[:-1],2,2)
        innovation=(feedback*anchor.clamp(-3.5,3.5)[...,None,None,:]).sum(-1)
        return shift+mode*innovation,m[...,6:].clamp(-1.1,1.0)


def objective(net,data):
    delta,logstd=net(data.x,data.residual)
    y=data.labels
    n=y.size(1)
    mask=torch.eye(n,dtype=torch.bool)
    scale=torch.tensor(SIGMA)
    m=data.center[:,None]+scale*delta
    sd=scale*logstd.exp()
    logy=y.log()
    residual=(m-logy[:,None])/scale
    nll=.5*(residual*(-logstd).exp()).square()+logstd
    absolute=F.smooth_l1_loss(residual[:,~mask],torch.zeros_like(residual[:,~mask]),beta=.7)
    timely=(math.log(2.)-m[...,1])/sd[...,1]
    gate=F.binary_cross_entropy_with_logits(1.6*timely[:,~mask],
            (y[:,None,:,1].expand_as(timely)[:,~mask]<=2.).float())
    # Closed-form fraction of area saved below the active cap.
    top=1.065*torch.quantile(data.center[...,0],.5,dim=1,keepdim=True).exp()
    cap=torch.where(y[...,1]<=2.,torch.minimum(top,y[...,0]),top)[:,:,None]
    z=(cap.log()-m[...,0])/sd[...,0]
    expected=torch.special.ndtr(z)-((m[...,0]-cap.log()+.5*sd[...,0].square()).exp()
                                 *torch.special.ndtr(z-sd[...,0]))
    gain=expected.clamp_min(0)*torch.special.ndtr(timely)
    actual=(1-y[:,None,:,0]/cap).clamp_min(0)*(y[:,None,:,1]<=2.)
    target=(actual.masked_fill(mask,-1.)/.018).softmax(-1)
    logp=(gain.masked_fill(mask,-1.)/.018).log_softmax(-1)
    portfolio=-(target*logp).sum(-1).mean()
    return absolute+.25*nll[:,~mask].mean()+.15*gate+.18*(portfolio-math.log(n-1))


def fit_network(data,dev,seed,epochs):
    torch.manual_seed(seed)
    model=Switch(data.x.size(-1))
    model.scale(data)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.006)
    best=None
    for ep in range(epochs):
        model.train()
        for ids in torch.randperm(len(data.x)).split(16):
            loss=objective(model,data.select(ids))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():score=float(objective(model,dev))
        require(math.isfinite(score),'nonfinite training loss')
        if best is None or score<best[0]:
            best=(score,deepcopy(model),ep+1)
    return best[1],dict(loss=best[0],epoch=best[2])


@torch.no_grad()
def fit_linear(data,dev):
    model=Switch(data.x.size(-1),0)
    model.scale(data)
    n=data.x.size(1)
    mask=~torch.eye(n,dtype=torch.bool)
    x=normalize(data.x,model.mean,model.std)[:,~mask].flatten(0,1)
    z=torch.cat((torch.ones(len(x),1),x),1)
    errors=data.residual
    target=errors[:,None].expand(-1,n,-1,-1)[:,~mask].flatten(0,1)
    anchor=errors[:,:,None].expand(-1,-1,n,-1)[:,~mask].flatten(0,1).clamp(-3.5,3.5)
    design=torch.cat((z,z*anchor[:,:1],z*anchor[:,1:]),1).double()
    lhs=design.T@design
    rhs=design.T@target.double()
    best=None
    for lam in (30.,300.,3000.,30000.):
        coeff=torch.linalg.solve(lhs+lam*torch.eye(len(lhs),dtype=lhs.dtype),rhs).float()
        matrix=coeff.view(3,-1,2).permute(2,0,1)
        aggregate=torch.cat((matrix[:,0],matrix[:,1:].flatten(0,1)),0)
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.weight[:6]=aggregate[:,1:]
        model.head.bias[:6]=aggregate[:,0]
        m,_=model(dev.x,dev.residual)
        valid=~torch.eye(dev.x.size(1),dtype=torch.bool)
        diff=m-dev.residual[:,None]
        model.head.bias[6:]=diff[:,valid].square().mean((0,1)).sqrt().log()
        score=float(objective(model,dev))
        if best is None or score<best[0]:best=(score,deepcopy(model),lam)
    return best[1],dict(loss=best[0],penalty=best[2])


def read(path):
    meta,state=tensors(path)
    require(meta['engine']==code() and meta['type']=='Switch','foreign switch weights')
    model=Switch(**meta['cfg'])
    model.load_state_dict(state,strict=True)
    require(all(torch.isfinite(v).all() for v in state.values()) and (model.std>0).all(),'invalid switch weights')
    return model.eval(),meta


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not a.legacy and a.limit==160 and a.dev_limit==36,'fixed training protocol')
    clock=cpu()
    a.out.mkdir(parents=True,exist_ok=True)
    rows,tuning=load(a)
    require(len(rows)==160 and len(tuning)==36,'parent count')
    nets,sources,choices=base(a.weights)
    conf=dict(fit=signature(rows),dev=signature(tuning),priors=sources,folds=4,epochs=a.epochs)
    print('training',conf,flush=True)
    data=prepare(a.train,rows,guesses(rows,nets,choices,True))
    dev=prepare(a.dev,tuning,guesses(tuning,nets,choices))
    print('pairs',len(rows)*12*11,'dimensions',data.x.shape[-1],round(cpu()-clock,2),flush=True)
    for label in ('pair_linear','counter','exchange'):
        for seed in ((0,) if label=='pair_linear' else SEEDS):
            if label=='pair_linear':model,stats=fit_linear(data,dev)
            else:
                fit=exchange(data,rows,seed) if label=='exchange' else data
                model,stats=fit_network(fit,dev,seed,a.epochs)
            target=a.out/(label.replace('_','-')+'-'+str(seed)+'.safetensors')
            receipt=dict(engine=code(),type='Switch',cfg=model.cfg,
                   data=dict(conf,seed=seed,method=label,selection=stats))
            h=store(target,model.state_dict(),receipt)
            restored,meta=read(target)
            with torch.no_grad():
                require(all(torch.equal(a,b) for a,b in
                         zip(model(dev.x,dev.residual),restored(dev.x,dev.residual),strict=True)),
                         'checkpoint replay')
            print(target.name,h,stats,round(cpu()-clock,3),flush=True)
            gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument('weights',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--epochs',type=int,default=36)
    train(p.parse_args())

