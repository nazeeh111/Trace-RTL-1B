"""Train separable area potentials for exact column construction.

Every update uses fitting rows only. For a gate structure the network
emits a shared base score and one cost per legal column of each internal
control. Exact constrained decoding is handled by closed_assignment.
"""
import closed_column as col
import closed_petition as pet
import closed_prices as priced
import closed_potential as learned
from closed_tree import (plan,Path,raw,check,sha,cpu,resource,freeze,json,argparse)
from closed_potential import (torch,np,nn,F,SEEDS,export,bytes_model,load_file,safe_open,sealed)
from closed_rebind import edits,problem
from closed_column import G,Q,C,MAX,COST
import math,time

MODES=('energy','blind','shuffled')
KIND='pin-column-energy-1'
SCALE=10000


def code():
    return sha(Path(__file__).read_bytes()+
              (col.code()+pet.code()+priced.code()+learned.code()).encode())


class Dataset:
    def __init__(self,folder,features,prices,limit):
        roots,h=plan(folder,'fit')
        n=limit or len(roots)
        t=cpu()
        bills,label=priced.read(prices,features,'fit',h,limit)
        k=pet.LIMIT+1
        check(len(bills)==n,'missing labels')
        offset=np.full((n,k),-1,np.int64)
        ids=np.zeros((n,k),np.int64)
        target=np.zeros((n,k),np.float32)
        g=np.zeros((n*k,G),np.float16)
        p=np.zeros((n*k,MAX,Q),np.float16)
        y=np.zeros((n*k,MAX,C),np.float16)
        anchors=[]
        pos=0
        seen=0
        for part,_,stamp in pet.read(features,'fit',h,limit):
            anchors.append(stamp)
            for r in part['rows']:
                base=roots[seen]
                check(r['key']==base['key'] and len(r['cells'])==len(bills[seen]),'bad labels')
                task,original=problem(base)
                selected={(m['term'][0],tuple(m['term'][1])) for m in r['cells']}
                pool={v.token():v for v in edits(task,original) if v.token() in selected}
                cache={}
                tags={}
                for j,c in enumerate(r['cells']):
                    key=c['term'][0],tuple(c['term'][1])
                    if key not in cache:cache[key]=col.program(task,pool[key])
                    f=cache[key]
                    words=tuple(c['words'])
                    pool[key].repair(task,words)
                    b=len(f.pins)
                    g[pos]=f.device
                    p[pos,:b]=f.pins
                    y[pos,:b]=f.encode(words)
                    offset[seen,j]=pos
                    ids[seen,j]=tags.setdefault(key,len(tags))
                    area,delay,_=bills[seen][j]
                    target[seen,j]=area if delay>=0 else 1.25*bills[seen][0][0]+1.
                    pos+=1
                seen+=1
            if seen==pet.BLOCK or seen%128==0:
                print('encode',seen,pos,round(cpu()-t,5),resource.getrusage(0).ru_maxrss,flush=True)
        check(seen==n and pos==sum(map(len,bills)) and np.isfinite(g).all() and
              np.isfinite(p).all() and np.isfinite(y).all(),'assignment data')
        self.source=dict(anchor=h,petitions=sha(raw(anchors)),labels=label,examples=n,actions=pos)
        self.offset=torch.from_numpy(offset)
        self.tags=torch.from_numpy(ids)
        self.target=torch.from_numpy(target)
        self.live=self.offset>=0
        self.device=torch.from_numpy(g[:pos])
        self.pin=torch.from_numpy(p[:pos])
        self.truth=torch.from_numpy(y[:pos])

    def batch(self,idx):
        live=self.live[idx]
        address=self.offset[idx][live]
        x=self.device[address].float(),self.pin[address].float(),self.truth[address].float()
        return x,live,self.tags[idx]

    def labels(self,mode,seed):
        y=self.target.clone()
        if mode=='shuffled':
            rng=np.random.default_rng(seed+37913)
            for i,active in enumerate(self.live):
                n=int(active.sum())
                y[i,1:n]=y[i,1:n][torch.from_numpy(rng.permutation(n-1))]
        return y


class Energy(nn.Module):
    def __init__(self,mode,width=48,latent=16):
        super().__init__()
        self.spec=dict(mode=mode,width=width,latent=latent)
        self.mode=mode
        check(mode in MODES and 8<=width<=192 and 4<=latent<=96,'unknown energy model')
        self.device=nn.Sequential(nn.Linear(G,width),nn.LayerNorm(width),nn.SiLU(),
                                  nn.Linear(width,width),nn.SiLU())
        self.base=nn.Linear(width,1)
        self.secret=nn.Sequential(nn.Linear(width+Q,width),nn.LayerNorm(width),nn.SiLU(),
                                  nn.Linear(width,latent))
        self.truth=nn.Sequential(nn.Linear(C,width),nn.LayerNorm(width),nn.SiLU(),
                                 nn.Linear(width,latent))
        self.norm=math.sqrt(latent)

    def context(self,g,p):
        if self.mode=='blind':
            g=g.clone()
            g[:,16:]=0.
            p=p.clone()
            p[:,:,16:]=0.
        context=self.device(g)
        delta=self.base(context).squeeze(-1)*5.
        device=g[:,0]*(160*COST)+delta
        cond=torch.cat((context[:,None,:].expand(-1,p.shape[1],-1),p),-1)
        return device,self.secret(cond)

    def response(self,h,c):
        if self.mode=='blind':
            c=c.clone()
            c[...,24:]=0.
        nominal=c[...,0]*(16*COST)
        return nominal+((h*self.truth(c)).sum(-1)/self.norm)*3.

    def forward(self,g,p,c):
        device,h=self.context(g,p)
        scores=self.response(h,c)
        return device+(scores*p[...,0]).sum(1)


def objective(pred,target,live,tags):
    # Arm-level centered and listwise losses. Add the residual after
    # removing a gate structure's mean to emphasize assignment quality.
    base=learned.objective(pred,target,live,'decoded')
    err=((pred-target)/(.06*target[:,:1]).clamp_min(1.))*live
    size=torch.zeros_like(pred).scatter_add_(1,tags,live.float())
    means=torch.zeros_like(pred).scatter_add_(1,tags,err)/size.clamp_min(1.)
    diff=err-means.gather(1,tags)
    active=live&(size.gather(1,tags)>1)
    pin=F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none')
    pin=(pin*active).sum(1)/active.sum(1).clamp_min(1.)
    return base+.35*pin.mean()


def restore(path):
    with safe_open(path,framework='pt') as f:meta=json.loads(f.metadata()['description'])
    cfg=meta['config']
    check(meta['kind']==KIND and meta['engine']==code() and cfg['mode']==meta['spec']['mode']
          and meta['format'] in ('fp32','int8'),'unrecognized decoder')
    net=Energy(**meta['spec'])
    if meta['format']=='int8':net=bytes_model(net)
    state=load_file(path)
    ref=net.state_dict()
    check(set(state)==set(ref) and all(v.dtype==ref[k].dtype and v.shape==ref[k].shape and
          torch.isfinite(v).all() for k,v in state.items()) and
          all((v>0).all() for k,v in state.items() if k.endswith('.s')),'weight mismatch')
    net.load_state_dict(state)
    return net.eval(),meta


@torch.inference_mode()
def evaluate(net,data,batch,labels):
    net.eval()
    pred=torch.zeros_like(labels)
    for idx in torch.arange(len(labels)).split(batch):
        x,live,_=data.batch(idx)
        v=net(*x)
        pred[idx]=torch.zeros_like(live,dtype=v.dtype).masked_scatter(live,v)
    check(torch.isfinite(pred).all(),'nonfinite prices')
    best=pred.masked_fill(~data.live,1.e6).argmin(1)
    gain=(1.-labels[torch.arange(len(labels)),best]/labels[:,0].clamp_min(.01)).clamp_min(0)
    return dict(fit=float(gain.mean()),mae=float((pred-labels).abs()[data.live].mean()))


def train(a,data,mode,seed):
    t=cpu()
    start=time.monotonic()
    torch.manual_seed(seed)
    path=a.out/(mode+'-'+str(seed))
    path.mkdir(parents=True,exist_ok=True)
    net=Energy(mode,a.width,a.latent)
    y=data.labels(mode,seed)
    n=len(y)
    cfg=dict(mode=mode,seed=seed,source=data.source,epochs=a.epochs,batch=a.batch,
             lr=a.lr,torch=str(torch.__version__))
    meta=dict(kind=KIND,spec=net.spec,config=cfg,engine=code())
    ident=sha(raw(meta))
    summary=path/'training.json'
    state=path/'state.pt'
    initial=path/'initial.safetensors'
    if summary.exists():
        history=json.loads(summary.read_bytes())
        check(history['tag']==ident and all(sha((path/f).read_bytes())==v
              for f,v in history['files'].items()),'different training')
        print('checked',mode,seed,ident,flush=True)
        return True
    trace=dict(updates=0,examples=0,history=[])
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.008,foreach=False)
    if state.exists():
        b=torch.load(state,map_location='cpu',weights_only=True)
        check(b['tag']==ident and b['initial']==sha(initial.read_bytes()),'bad checkpoint')
        net.load_state_dict(b['model'])
        opt.load_state_dict(b['optimizer'])
        trace=b['trace']
    else:export(initial,net,dict(meta,format='fp32',epoch=0))
    def save():
        tmp=state.with_suffix('.next')
        torch.save(dict(tag=ident,model=net.state_dict(),optimizer=opt.state_dict(),
                        trace=trace,initial=sha(initial.read_bytes())),tmp)
        tmp.replace(state)
    save()
    nb=math.ceil(n/a.batch)
    total=nb*a.epochs
    print('begin',mode,seed,ident,sum(q.numel() for q in net.parameters()),total,trace['updates'],
          flush=True)
    for k in range(trace['updates']//nb,a.epochs):
        net.train()
        order=torch.randperm(n,generator=torch.Generator().manual_seed(seed+k+13387))
        for j,idx in enumerate(order.split(a.batch)):
            u=trace['updates']
            if k*nb+j<u:continue
            check(k*nb+j==u,'recovery offset')
            lr=a.lr*(.15+.425*(1.+math.cos(math.pi*u/total)))
            for group in opt.param_groups:group['lr']=lr
            x,live,groups=data.batch(idx)
            opt.zero_grad(set_to_none=True)
            price=net(*x)
            pred=torch.zeros_like(live,dtype=price.dtype).masked_scatter(live,price)
            loss=objective(pred,y[idx],live,groups)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
            opt.step()
            trace['updates']+=1
            trace['examples']+=len(idx)
            if j+1==nb:
                check(trace['examples']==(k+1)*n,'incomplete epoch')
                trace['history'].append((k+1,loss.item(),grad.item()))
                print('epoch',mode,seed,k+1,round(loss.item(),6),round(cpu()-t,3),
                      resource.getrusage(0).ru_maxrss,flush=True)
            if j+1==nb or trace['updates']==a.pause:save()
            if trace['updates']==a.pause:
                print('paused',trace['updates'],flush=True)
                return False
    check(trace['updates']==total and trace['examples']==n*a.epochs
          and len(trace['history'])==a.epochs,'training incomplete')
    files={initial.name:sha(initial.read_bytes())}
    scores={}
    for z,file,fmt in ((net,'net.safetensors','fp32'),(bytes_model(net),'net.int8.safetensors','int8')):
        files[file]=export(path/file,z,dict(meta,format=fmt,epoch=a.epochs))
        restored,_=restore(path/file)
        scores[fmt]=evaluate(restored,data,a.batch,y)
    report=dict(tag=ident,trace=trace,files=files,fit=scores,config=cfg)
    sealed(summary,raw(report)+b'\n')
    print('trained',mode,seed,files['net.int8.safetensors'],scores,round(cpu()-t,4),
           round(time.monotonic()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
    return True


def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    check(1<=a.epochs<=90 and 1<=a.batch<=128 and 0<a.lr<=.03 and a.pause>=0,'training options')
    data=Dataset(a.input,a.petitions,a.prices,a.limit or None)
    print('fit',data.source,flush=True)
    for seed in a.seeds:
        for mode in a.modes:
            if not train(a,data,mode,seed):return


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','petitions','prices','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    for k,v in dict(epochs=12,batch=16,width=48,latent=16,lr=.002,pause=0,limit=0).items():
        ap.add_argument('--'+k,type=type(v),default=v)
    run(ap.parse_args())
