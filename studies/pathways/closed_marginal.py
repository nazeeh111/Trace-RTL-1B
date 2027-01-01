"""Learn nonnegative diminishing marginal gains for blind three-ticket search.

Fit every eligible context of zero, one or two previously chosen graphs.
The decoder consumes no measured outcomes, including earlier ticket costs.
"""
from itertools import combinations
import math,time
import closed_overlap as overlap
import closed_tree as tree
from closed_overlap import (NODE,PAIR,S,T,D,EXTRA,KINDS,MAX,check,raw,sha,Path,cpu,
                            resource,freeze,torch,np,argparse,json)
from closed_potential import (nn,F,export,bytes_model,safe_open,load_file,sealed,SEEDS)

MODES=('marginal','point','blind','shuffled')
KIND='declining-marginal-1'
CONTEXTS=[(0,0),*((k,0) for k in range(1,MAX)),*combinations(range(1,MAX),2)]
FIRST=torch.tensor([a for a,b in CONTEXTS])
SECOND=torch.tensor([b for a,b in CONTEXTS])


def code():return sha(Path(__file__).read_bytes()+overlap.code().encode())


class Parents:
    def __init__(self,source,folder,fold):
        self.source=source
        self.fold=fold
        self.rows,self.plan=tree.plan(source,fold)
        tensors,self.features=overlap.read(folder,fold,self.plan)
        self.x=torch.from_numpy(tensors['x']).float()
        self.z=torch.from_numpy(tensors['pairs']).float()
        self.live=torch.from_numpy(tensors['live'])
        self.static=tensors['prices']
        check(len(self.x)==len(self.rows) and self.live[:,0].all(),'population')

    def targets(self,mode,seed):
        check(self.fold=='fit','outcome boundary')
        labels,digest=tree.costs(self.source,'fit',self.plan,'decoded')
        values=torch.zeros_like(self.live,dtype=torch.float32)
        rng=np.random.default_rng(seed+39479)
        for i,y in enumerate(labels):
            a,s,_=y[0]
            ids=torch.where(self.live[i])[0].tolist()
            check(ids[0]==0 and s>=0,'ineligible parent')
            gains=[max(0.,(1-y[j][0]/a)*20) if y[j][1]>=0 and a>0 else 0. for j in ids[1:]]
            if mode=='shuffled':rng.shuffle(gains)
            if gains:values[i,ids[1:]]=torch.tensor(gains)
        return values,digest


class Marginals(nn.Module):
    def __init__(self,mode,width=32,components=4):
        super().__init__()
        check(mode in MODES and 8<=width<=128 and 1<=components<=32,'unsupported model')
        self.spec=dict(mode=mode,width=width,components=components)
        self.mode=mode
        self.node=nn.Sequential(nn.Linear(NODE,width),nn.LayerNorm(width),nn.SiLU(),
                                nn.Linear(width,width),nn.SiLU())
        self.base=nn.Linear(width,components)
        self.interaction=nn.Sequential(nn.Linear(2*width+PAIR,width),nn.SiLU(),
                                       nn.Linear(width,components))

    def forward(self,x,z):
        if self.mode=='blind':
            x=x.clone()
            for offset in (0,D+EXTRA):x[...,offset+S:offset+S+T]=0
            z=z.clone()
            z[...,9:18]=0.
            z[...,3*KINDS+2]=0.
        h=self.node(x)
        base=F.softplus(self.base(h))
        # The first context member is j. The proposed ticket is i.
        u=h[:,None].expand(-1,MAX,-1,-1)
        pair=torch.cat([u,u.transpose(1,2),z],dim=-1)
        logits=self.interaction(pair)
        left=torch.sigmoid(logits+.35)
        if self.mode=='point':left=torch.ones_like(left)
        available=torch.cat([torch.ones_like(left[:,:1]),left[:,1:]],dim=1)
        return base,available


def objective(base,available,live,gains,mode):
    current=torch.maximum(gains[:,FIRST],gains[:,SECOND])
    target=(gains[:,None,:]-current[:,:,None]).clamp_min(0.)
    ready=live[:,FIRST]&live[:,SECOND]
    ids=torch.arange(MAX)
    option=(ids>0)&(ids!=FIRST[:,None])&(ids!=SECOND[:,None])
    valid=ready[:,:,None]&live[:,None,:]&option
    est=(base[:,None]*available[:,FIRST]*available[:,SECOND]).mean(3)
    err=(est-target).square()
    terms=[]
    for sl in (slice(0,1),slice(1,MAX),slice(MAX,None)):
        m=valid[:,sl]
        count=m.sum((1,2))
        mean=(err[:,sl]*m).sum((1,2))/count.clamp_min(1.)
        terms.append(mean.sum()/(count>0).sum().clamp_min(1.))
    return terms[0] if mode=='point' else (.34*terms[0]+.33*terms[1]+.33*terms[2])


def restore(path):
    with safe_open(path,framework='pt') as source:h=json.loads(source.metadata()['description'])
    check(h['kind']==KIND and h['engine']==code() and h['config']['mode']==h['spec']['mode']
          and h['format'] in ('fp32','int8'),'state metadata')
    net=Marginals(**h['spec'])
    if h['format']=='int8':net=bytes_model(net)
    state=load_file(path)
    ref=net.state_dict()
    check(set(ref)==set(state) and all(w.shape==ref[k].shape and w.dtype==ref[k].dtype
          and torch.isfinite(w).all() for k,w in state.items())
          and all((w>0).all() for k,w in state.items() if k.endswith('.s')),'bad weights')
    net.load_state_dict(state)
    return net.eval(),h


@torch.inference_mode()
def predict(net,data):
    net.eval()
    groups=[]
    for idx in torch.arange(len(data.rows)).split(32):groups.append(net(data.x[idx],data.z[idx]))
    value=torch.cat([a for a,b in groups])
    keep=torch.cat([b for a,b in groups])
    check(torch.isfinite(value).all() and torch.isfinite(keep).all() and
          value.min()>=0 and keep.min()>=0 and keep.max()<=1,'marginal range')
    return value,keep


def choose(data,value,keep,start=None):
    a,b=value.numpy(),keep.numpy()
    valid=data.live.numpy()
    choices=[]
    for j,r in enumerate(data.rows):
        selectable=set(np.where(valid[j])[0].tolist())-{0}
        order=[]
        margin=a[j].copy()
        if start is not None and start[j]:
            k=start[j][0]
            check(k in selectable,'first ticket changed')
            order.append(k)
            selectable.remove(k)
            margin*=b[j,k]
        while len(order)<3 and selectable:
            k=min(selectable,key=lambda q:(-float(margin[q].sum()),q))
            selectable.remove(k)
            order.append(k)
            margin*=b[j,k]
        choices.append(order)
    return choices


@torch.inference_mode()
def fit_score(net,data,y):
    choices=choose(data,*predict(net,data))
    outcome=[]
    for j,group in enumerate(choices):
        gains=[float(y[j,k])*5. for k in group]
        outcome.append((gains[0] if gains else 0.,max([0.,*gains])))
    q=np.mean(outcome,axis=0)
    return dict(first=float(q[0]),three=float(q[1]))


def train(a,data,mode,seed):
    stamp=cpu()
    now=time.monotonic()
    torch.manual_seed(seed)
    net=Marginals(mode,a.width,a.components)
    y,digest=data.targets(mode,seed)
    n=len(data.rows)
    path=a.out/(mode+'-'+str(seed))
    path.mkdir(exist_ok=True,parents=True)
    cfg=dict(mode=mode,seed=seed,features=data.features,plan=data.plan,labels=digest,examples=n,
             epochs=a.epochs,batch=a.batch,lr=a.lr,torch=str(torch.__version__))
    meta=dict(engine=code(),kind=KIND,config=cfg,spec=net.spec)
    tag=sha(raw(meta))
    initial=path/'initial.safetensors'
    state=path/'state.pt'
    history=path/'training.json'
    if history.exists():
        obj=json.loads(history.read_bytes())
        check(obj['tag']==tag and all(sha((path/k).read_bytes())==v for k,v in obj['files'].items()),
              'run changed')
        print('checked',mode,seed,tag,flush=True)
        return True
    trace=dict(updates=0,examples=0,history=[])
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.009,foreach=False)
    if state.exists():
        obj=torch.load(state,map_location='cpu',weights_only=True)
        check(obj['tag']==tag and obj['initial']==sha(initial.read_bytes()),'wrong checkpoint')
        net.load_state_dict(obj['model'])
        opt.load_state_dict(obj['optimizer'])
        trace=obj['trace']
    else:export(initial,net,dict(meta,format='fp32',epoch=0))
    def save():
        temp=state.with_suffix('.next')
        torch.save(dict(tag=tag,trace=trace,model=net.state_dict(),optimizer=opt.state_dict(),
                   initial=sha(initial.read_bytes())),temp)
        temp.replace(state)
    save()
    nb=math.ceil(n/a.batch)
    total=nb*a.epochs
    print('start',mode,seed,tag,total,trace['updates'],sum(q.numel() for q in net.parameters()),
          flush=True)
    for e in range(trace['updates']//nb,a.epochs):
        net.train()
        order=torch.randperm(n,generator=torch.Generator().manual_seed(seed+e+13387))
        for j,idx in enumerate(order.split(a.batch)):
            pos=trace['updates']
            if e*nb+j<pos:continue
            check(e*nb+j==pos,'resume mismatch')
            lr=a.lr*(.15+.425*(1.+math.cos(math.pi*pos/total)))
            for g in opt.param_groups:g['lr']=lr
            opt.zero_grad(set_to_none=True)
            base,b=net(data.x[idx],data.z[idx])
            loss=objective(base,b,data.live[idx],y[idx],mode)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
            opt.step()
            trace['updates']+=1
            trace['examples']+=len(idx)
            if j+1==nb:
                check(trace['examples']==(e+1)*n,'training coverage')
                trace['history'].append([e+1,loss.item(),grad.item()])
                print('epoch',mode,seed,e+1,round(loss.item(),5),round(cpu()-stamp,4),
                      resource.getrusage(0).ru_maxrss,flush=True)
            if j+1==nb or trace['updates']==a.pause:save()
            if trace['updates']==a.pause:
                print('paused',trace['updates'],flush=True)
                return False
    check(trace['updates']==total and trace['examples']==a.epochs*n and len(trace['history'])==a.epochs,
          'missing updates')
    files={initial.name:sha(initial.read_bytes())}
    fit={}
    for m,filename,fmt in ((net,'net.safetensors','fp32'),(bytes_model(net),'net.int8.safetensors','int8')):
        files[filename]=export(path/filename,m,dict(meta,epoch=a.epochs,format=fmt))
        restored,_=restore(path/filename)
        fit[fmt]=fit_score(restored,data,y)
    sealed(history,raw(dict(tag=tag,config=cfg,trace=trace,files=files,fit=fit))+b'\n')
    print('done',mode,seed,files['net.int8.safetensors'],fit,round(cpu()-stamp,4),
          round(time.monotonic()-now,4),resource.getrusage(0).ru_maxrss,flush=True)
    return True


def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    check(1<=a.epochs<=80 and 1<=a.batch<=96 and 0<a.lr<=.03,'training settings')
    data=Parents(a.input,a.features,'fit')
    print('data',data.features,len(data.rows),int(data.live.sum()),resource.getrusage(0).ru_maxrss,
          flush=True)
    for seed in a.seeds:
        for mode in a.modes:
            if not train(a,data,mode,seed):return


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','features','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    for k,v in dict(width=32,components=4,batch=16,lr=.003,epochs=12,pause=0).items():
        ap.add_argument('--'+k,type=type(v),default=v)
    run(ap.parse_args())
