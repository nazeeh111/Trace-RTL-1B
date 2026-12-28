"""Learn the savings still available, conditional on observed immediate prices.

Both children are priced on the same partial circuit. The first
difference is known. A shared neural network predicts the reduction
possible on each side using the remaining shift distances. A
conservative variant interpolates toward zero to test calibration.
"""
from divider import (Writer,Layer,torch,F,nn,raw,sha,Path,Counter,cpu,time,require,
        random,dataset,math,resource,json,argparse,write,store,read,quantized,
        dynamic,replace,code as source)



def code():return sha(Path(__file__).read_bytes()+source().encode())


class Residual(nn.Module):
    def __init__(self,h=48,view='full'):
        super().__init__()
        self.cfg=dict(h=h,view=view)
        self.view=view
        self.band=nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,6))
        self.encode=nn.Sequential(nn.Linear(34+48,h),nn.SiLU(),Layer(h))
        self.delta=nn.Sequential(nn.Linear(2*h+6,2*h),nn.SiLU(),
                    nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,1))
        self.hardware=nn.Linear(h,2)

    def signal(self,x):
        token=x[:,:34]
        bands=x[:,34:].reshape(len(x),8,10)
        if self.view=='local':bands=torch.zeros_like(bands)
        if self.view=='no-phase':
            bands=torch.cat([bands[:,:,:1],torch.zeros_like(bands[:,:,1:])],2)
        if self.view=='prior':
            token=torch.zeros_like(token)
            bands=torch.zeros_like(bands)
        return self.encode(torch.cat([token,self.band(bands).flatten(1)],1))

    def relief(self,h,price,k,j):
        # Shape [parents, 2, actions, features]. Equivariant under
        # exchanging the two children. At termination relief is zero.
        if j==k:return torch.zeros_like(price)
        ctx=price.new_tensor([k/6.,j/k,1.-j/k])
        centered=price-price.mean(1,keepdim=True)
        rate=price/20.-math.log((1<<k)*7*(k+1))
        x=torch.cat([h,h.flip(1),centered[:,:,:,None],centered.abs()[:,:,:,None],
                    rate[:,:,:,None],ctx.expand(*price.shape,3)],-1)
        return F.softplus(self.delta(x).squeeze(-1))


def loss(model,x,y,available,hardware,method):
    b,n=y.shape
    k=n.bit_length()-1
    hidden=model.signal(x.flatten(0,1)).view(b,n,-1)
    value=20.*y.log()
    hscore=model.hardware(hidden)
    objective=0.
    layers=[]
    # Discounting is a separate evaluation protocol, not a second
    # network trained with a changed residual target.
    for j in range(1,k+1):
        count=1<<j
        immediate=value[:,:count].reshape(b,2,-1)
        gain=model.relief(hidden[:,:count].reshape(b,2,-1,hidden.size(2)),immediate,k,j)
        labels=value.reshape(b,-1,2,count//2).amin(1)
        if method=='limited' and j<k:
            labels=value[:,:2*count].reshape(b,2,2,-1).amin(1)
        saving=(immediate-labels).clamp_min(0)
        if method=='shuffled':saving=saving.flip(0)
        if method=='zero':saving=torch.zeros_like(saving)
        layers.append(gain.detach())
        if j==k:continue
        residual=immediate-gain
        outcome=immediate-saving
        difference=residual[:,0]-residual[:,1]
        target=outcome[:,0]-outcome[:,1]
        weight=1.+2.*((immediate[:,0]-immediate[:,1])*target<0).float()
        # Weight actions whose preference flips after completing the
        # rest of the architecture. Keep ordinary actions for calibration.
        cost=F.smooth_l1_loss(difference,target,reduction='none',beta=.40)
        fit=F.smooth_l1_loss(gain,saving,beta=.50)
        objective=objective+((weight*cost).mean()+.24*fit)/(k-1)
    if method=='joint' and available.any():
        from fit_divider import compare
        label=hardware.clamp_min(.001).log()*20.
        objective=objective+.45*(compare(value+hscore[:,:,0],label[:,:,0],available)+
                          .18*compare(hscore[:,:,1],label[:,:,1],available))
    return objective,layers


def stats(y,gains,c):
    b,n=y.shape
    idx=torch.arange(b)
    k=n.bit_length()-1
    optimum=y.min(1).values
    oracle=y.argmin(1)
    greedy=torch.zeros(b,dtype=torch.long)
    for j in range(k):
        step=1<<j
        greedy=greedy+step*(y[idx,greedy+step]<y[idx,greedy]).long()
    c.update(n=b,oracle=int(optimum.sum()),steps=b*2*k)
    def report(tag,where):
        z=y[idx,where]
        c[tag+'.hit']+=int((z==optimum).sum())
        c[tag+'.gap']+=float((100*(z/optimum-1.)).sum())
        c[tag+'.wins']+=int((z<y[idx,greedy]).sum())
        c[tag+'.loss']+=int((z>y[idx,greedy]).sum())
    report('greedy',greedy)
    report('low',(1<<(k//2))-1)
    report('high',n-(1<<(k//2)))
    for tag,w in [('first',1.),('half',.5),('strong',1.5),('shy',.2)]:
        active=torch.zeros(b,dtype=torch.long)
        for j,v in enumerate(gains):
            step=1<<j
            base=y[:,:2*step].view(b,2,-1).log()*20.
            cost=base-w*v
            active=active+step*cost[idx,:,active].argmin(1)
        report(tag,active)


def epoch(net,sets,opt,a,j):
    t=cpu()
    count=0
    total=0.
    data=Counter()
    blocks=[]
    rng=random.Random('estimate.%d/%d'%(a.seed,j))
    for k,v in sorted(sets.items()):
        idx=list(range(len(v.x)))
        if opt:rng.shuffle(idx)
        for i in range(0,len(idx),a.batch):blocks.append((k,idx[i:i+a.batch]))
    if opt:rng.shuffle(blocks)
    net.train(opt is not None)
    with torch.set_grad_enabled(opt is not None):
        for k,idx in blocks:
            v=sets[k]
            if opt:opt.zero_grad(set_to_none=True)
            score,gains=loss(net,v.x[idx],v.scores[idx],v.measured[idx],v.labels[idx],a.method)
            require(torch.isfinite(score).item(),'invalid objective')
            count+=len(idx)
            total+=len(idx)*score.detach().item()
            if opt:
                score.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
            else:stats(v.scores[idx],gains,data)
    return dict(cpu=cpu()-t,parents=count,loss=total/count,stats=dict(data))


def report(r):
    t=r['stats']
    return [round(t[name+'.gap']/t['n'],3) for name in
           ('first','greedy','half','strong','shy')]+[t['first.hit'],t['first.wins'],t['first.loss']]


def save(net,f,cfg,q8=False):
    weights={k:v.detach().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):weights[k+'.int8'],weights[k+'.scale']=quantized(weights.pop(k+'.weight'))
    return store(f,weights,dict(config=net.cfg,kind='switch-relief',engine=code(),
                  meta=cfg,precision='int8' if q8 else 'float32'))


def restore(path):
    meta,state=read(path)
    require(meta['engine']==code() and meta['kind']=='switch-relief','wrong model')
    cfg=meta['config']
    require(4<=cfg['h']<=512 and cfg['view'] in ('full','prior','local','no-phase'),'model size')
    model=Residual(**cfg)
    adapters={}
    if meta['precision']=='int8':
        for k,v in model.named_modules():
            if not isinstance(v,nn.Linear):continue
            q=state.pop(k+'.int8')
            scale=state.pop(k+'.scale')
            adapters[k]=dynamic(q,scale,state.get(k+'.bias'))
            state[k+'.weight']=q.float()*scale[:,None]
    else:require(meta['precision']=='float32','precision')
    model.load_state_dict(state)
    for k,v in adapters.items():replace(model,k,v)
    return model.eval(),meta


def train(a):
    t=cpu()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    inputs,valid,counts,token=dataset(a)
    model=Residual(a.h,a.view)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.015)
    cfg=dict(engine=code(),token=token,parameters=sum(v.numel() for v in model.parameters()),
           **{k:v for k,v in vars(a).items() if k!='stop' and not isinstance(v,Path)})
    a.out.mkdir(parents=True,exist_ok=True)
    resume=a.out/'resume.pt'
    record=[]
    if resume.exists():
        q=torch.load(resume,map_location='cpu',weights_only=True)
        require(q['cfg']==cfg,'checkpoint configuration')
        model.load_state_dict(q['net'])
        opt.load_state_dict(q['opt'])
        torch.set_rng_state(q['rng'])
        record=q['log']
    else:save(model,a.out/'initial.safetensors',cfg,False)
    print(token,cfg['parameters'],len(record),counts,flush=True)
    for j in range(len(record),a.epochs):
        for g in opt.param_groups:g['lr']=a.lr*(.08+.92*(.5+.5*math.cos(math.pi*j/a.epochs)))
        tr=epoch(model,inputs,opt,a,j)
        vs=epoch(model,valid,None,a,j)
        record.append(dict(train=tr,valid=vs))
        print(j,round(tr['loss'],4),round(vs['loss'],4),report(vs),round(tr['cpu'],3),flush=True)
        tmp=resume.with_suffix('.part')
        torch.save(dict(cfg=cfg,log=record,net=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),tmp)
        tmp.replace(resume)
        if j+1==a.stop:return
    tests={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        if k!='initial':save(model,f,cfg,k=='int8')
        net,meta=restore(f)
        require(meta['meta']==cfg,'configuration')
        vs=epoch(net,valid,None,a,a.epochs)
        tests[k]=dict(sha=sha(f.read_bytes()),metrics=vs)
        print(k,report(vs),flush=True)
    write(a.out/'scores.json',dict(config=cfg,data=counts,log=record,check=tests,cpu=cpu()-t,
              wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','prices','signals','feedback','out'):p.add_argument(k,type=Path)
    p.add_argument('--view',choices=('full','prior','local','no-phase'),default='full')
    p.add_argument('--method',choices=('future','limited','zero','joint','shuffled'),default='future')
    for k,v in dict(train=4096,valid=256,measured=0,h=48,epochs=16,seed=329,batch=64,
                    lr=.002,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    a=p.parse_args()
    require(0<=a.measured<=a.train and (a.method!='joint' or a.measured>0),'labels')
    train(a)

