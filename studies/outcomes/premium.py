"""Learn the downstream cost of *actions* from a frozen decoder's own rollouts.

Use only states for which the same concrete available wires and output
relation support different ready actions in completed solutions. Targets
are optimistic observational costs. They are not the cost of an optimal
completion and cannot prove an improvement. The cold-start adapter is
exactly zero. A bounded residual has no way to enable illegal actions.
"""
from postmap import (Path,sys,HERE,STUDY,LIVE,BASE,accelerated,torch,sha,raw,
     check,json,np,Counter,defaultdict,sqlite3,resource,argparse,os,time,model,
     freeze,read,cpu,code as postmap,inspect,nn,F,load_file,save_file,safe_open,math)
from policy import bytes_model


INPUT=69
HIDDEN=40
TASKS=('phase','size','single','shared','latency1','latency4')
ARMS=('shared','paired','semantic','representation','single','phase','shuffled',
      'calibration','myopic','latency4','joint')
QUANT=('fp32','int8')


def code():return sha(Path(__file__).read_bytes()+postmap().encode())


def digest_cfg(c):return sha(raw(c))


class Head(nn.Module):
    """Per-action utility, with no observation of other witnessed actions."""
    def __init__(self,arm,width=48,bound=4.):
        super().__init__()
        self.cfg=dict(arm=arm,width=width,bound=bound)
        check(arm in ARMS and 1<=width<=256 and 0<bound<=8,'architecture')
        self.register_buffer('center',torch.zeros(INPUT))
        self.register_buffer('scale',torch.ones(INPUT))
        flags=torch.ones(INPUT)
        if arm=='semantic':flags[:HIDDEN]=0
        if arm=='representation':flags[HIDDEN:-3]=0
        if arm=='calibration':flags[:-3]=0
        self.register_buffer('flags',flags)
        self.projection=nn.Linear(INPUT,width*2)
        self.fuse=nn.Linear(width,width)
        self.readout=nn.Linear(width,2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def normalize(self,x):
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0,unbiased=False).clamp_min(.04))

    def forward(self,x,shared=True):
        z=((x-self.center)/self.scale).clamp(-5,5)*self.flags
        u,w=self.projection(z).chunk(2,-1)
        y=F.silu(u)*torch.sigmoid(w)
        z=self.readout(y+F.silu(self.fuse(y)))
        # A single paired network can respond to changes in the number
        # of data columns. Fitting this head prices both configurations.
        value=z[...,0]+(z[...,1]*(1. if shared else -1.) if self.cfg['arm']=='paired' else 0.)
        b=self.cfg['bound']
        return b*torch.tanh(value/b)


class Writer:
    """Strictly preserve V3's legal set and reweight only the joint logits."""
    def __init__(self,actor,head,direction=1.,shared=True):
        self.inner=actor
        self.model=actor.model
        self.stats=actor.stats
        self.head=head
        self.direction=float(direction)
        self.shared=bool(shared)
        check(-2<=self.direction<=2,'invalid scale')

    @torch.inference_mode()
    def score(self,batch):
        with accelerated():
            x,s,m=inspect(self.inner,batch)
            gain=self.head(x,self.shared)*self.direction
        check(gain.shape==s.shape and torch.isfinite(gain).all(),'non-finite adjustment')
        self.stats.update(batches=1,frontiers=len(batch),scores=s.numel())
        # Joint sum is the only consumer-level score. Do not charge a
        # second softmax penalty when only a subset of moves fit a beam.
        h=(s+gain).masked_fill(~m,-1.e4)
        base=h.amax(-1)
        return base.numpy(),(h-base[...,None]).numpy(),m.numpy()


def restore(path,expected=None):
    if expected is not None:check(sha(path.read_bytes())==expected,'adapter digest mismatch')
    with safe_open(path,framework='pt',device='cpu') as f:
        meta=json.loads(f.metadata()['schema'])
    check(meta['version']==code() and meta['quant'] in QUANT,'incompatible adapter')
    head=Head(**meta['net']).eval()
    if meta['quant']=='int8':head=bytes_model(head)
    head.load_state_dict(load_file(path),strict=True)
    check(all(torch.isfinite(x).all() for x in head.state_dict().values()),'invalid checkpoint')
    return head,meta


def export(path,head,job,seed,step,q):
    meta=dict(version=code(),net=head.cfg,job=job,seed=seed,step=step,quant=q)
    tmp=path.with_suffix('.writing')
    w=head.eval() if q=='fp32' else bytes_model(head)
    save_file(w.state_dict(),tmp,metadata={'schema':raw(meta).decode()})
    os.replace(tmp,path)
    return sha(path.read_bytes())


def ledger(path,end):
    con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads(con.execute('select stamp from settings where i=0').fetchone()[0])
    check(cfg['version']==postmap() and 40<=end<=1024 and end%8==0,'training scope')
    groups=[[],[]]
    batches=[]
    for i in range(0,end,8):
        result=read(con,i)
        check(result and result['i']==i,'missing fitting group '+str(i))
        batches.append([i,result['key'],digest_cfg(result['rows'])])
        slot=int(i//8%5==4)
        groups[slot].extend(result['rows'])
    con.close()
    summary={}
    seen=set()
    parents=set()
    for slot,name in enumerate(['fit','selection']):
        before=len(groups[slot])
        keep=[]
        newparents=set()
        for row in groups[slot]:
            key=row['full']
            if row['parent'] in parents or key in seen:continue
            keep.append(row)
            seen.add(key)
            newparents.add(row['parent'])
        parents.update(newparents)
        check(keep,'missing observations')
        groups[slot]=keep
        summary[name]=dict(parents=len(newparents),rows=len(keep),removed=before-len(keep),
            roots=sum(q['depth']==0 for q in keep),options=sum(len(q['options']) for q in keep))
    return groups,dict(source=digest_cfg(cfg),batches=batches,splits=summary)


def tensors(group):
    n=len(group)
    m=max(len(row['options']) for row in group)
    x=torch.zeros(n,m,INPUT)
    labels=torch.full((n,m,6),1.e7)
    score=torch.full((n,m),-1.e5)
    mask=torch.zeros(n,m,dtype=torch.bool)
    root=torch.zeros(n,dtype=torch.bool)
    for i,row in enumerate(group):
        k=len(row['options'])
        root[i]=row['depth']==0
        data=np.frombuffer(bytes.fromhex(row['x']),np.float16)
        x[i,:k]=torch.from_numpy(data.astype(np.float32).reshape(k,INPUT))
        labels[i,:k]=torch.tensor(row['label'])
        score[i,:k]=torch.tensor(row['base'])
        mask[i,:k]=True
    check(torch.isfinite(x).all() and torch.isfinite(labels).all() and
        torch.isfinite(score).all() and mask.sum(1).min()>=2,'bad records')
    return x,labels,score,mask,root


def prices(y,arm):
    if arm=='myopic':return y[...,1]
    if arm=='joint':
        # One X1 inverter of cost for 20 ps in an otherwise feasible cone.
        return y[...,3]+13.3*y[...,5]
    if arm not in TASKS:return y[...,3]
    return y[...,TASKS.index(arm)]


def pairs(c,m):
    delta=c[:,None,:]-c[:,:,None]
    keep=m[:,:,None]&m[:,None,:]&(delta>1.e-5)
    w=keep*delta.clamp_min(0).sqrt()
    return w/w.sum((1,2),keepdim=True).clamp_min(1.e-8)


def relabel(c,m,rng):
    # Preserve support, ties, number of choices, and multiset of costs.
    indices=torch.rand(c.shape,generator=rng).masked_fill(~m,2.).argsort(dim=1,stable=True)
    return c.gather(1,indices)


def objectives(labels,mask,arm,seed):
    rng=torch.Generator().manual_seed(seed*73+1)
    q=prices(labels,arm)
    if arm=='shuffled':q=relabel(q,mask,rng)
    versions=[(True,pairs(q,mask))]
    if arm=='paired':versions.append((False,pairs(labels[...,2],mask)))
    return versions


def train_loss(head,x,base,m,groups):
    losses=[]
    for share,w in groups:
        shift=head(x,share)
        score=base+shift
        penalty=F.softplus(score[:,None,:]-score[:,:,None])
        rows=w.sum((1,2))>.5
        losses.append((penalty*w).sum()/rows.sum().clamp_min(1)+
                      .012*(shift.square()*m).sum()/m.sum().clamp_min(1))
    return torch.stack(losses).mean()


def winner(c,m):
    low=c.masked_fill(~m,float('inf')).amin(1)
    return m&((c-low[:,None]).abs()<1.e-5)


def details(c,base,score,m,sel):
    v=winner(c,m)
    sel=sel&((m&~v).any(1))
    i=torch.arange(len(c))
    old=base.masked_fill(~m,-1.e6).argmax(1)
    new=score.masked_fill(~m,-1.e6).argmax(1)
    a=c[i,old]
    b=c[i,new]
    regret=b-c.masked_fill(~m,1.e8).amin(1)
    pairs_good=pairs(c,m)
    concordant=((score[:,:,None]-score[:,None,:])>0.).float()
    return dict(n=int(sel.sum()),right=int(v[i,new][sel].sum()),old=int(v[i,old][sel].sum()),
          better=int(((a-b)>1.e-5)[sel].sum()),worse=int(((b-a)>1.e-5)[sel].sum()),
          saved=float((a-b)[sel].double().sum()),missed=float(regret[sel].double().sum()),
          pairs=float((concordant*pairs_good)[sel].double().sum()))


@torch.inference_mode()
def diagnose(head,rows):
    x,y,base,m,root=rows
    with accelerated():
        scores=[base+head(x,k) for k in (False,True)]
    incompatible=~(winner(y[...,2],m)&winner(y[...,3],m)).any(1)
    opposed=~(winner(y[...,0],m)&winner(y[...,3],m)).any(1)
    reports={}
    for j,subset in [('all',torch.ones_like(root)),('root',root),('reversal',incompatible),
                     ('opposed',opposed)]:
        reports[j]={}
        for k in ('phase','single','shared','latency4'):
            c=y[...,TASKS.index(k)]
            reports[j][k]=details(c,base,scores[int(k!='single')],m,subset)
    reports['counterfactual']=dict(single_on_shared=details(y[...,3],base,scores[0],m,incompatible),
                   shared_on_single=details(y[...,2],base,scores[1],m,incompatible))
    return reports


def fit(a,task,seed,job,tr,dev,dst):
    z=cpu()
    torch.manual_seed(seed)
    head=Head(task,a.width,a.bound)
    x,y,base,m,root=tr
    head.normalize(x[m])
    groups=objectives(y,m,task,seed)
    init=diagnose(head,dev)
    check(init['all']['shared']['better']==init['all']['shared']['worse']==0,'nonzero start')
    initial=export(dst.with_suffix('.base.safetensors'),head,job,seed,0,'fp32')
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.02)
    rng=torch.Generator().manual_seed(19+seed)
    curve=[]
    for step in range(1,a.epochs+1):
        head.train()
        acc=0.
        for ii in torch.randperm(len(x),generator=rng).split(a.batch):
            loss=train_loss(head,x[ii],base[ii],m[ii],[(f,w[ii]) for f,w in groups])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            acc+=float(loss.detach())*len(ii)
        curve.append(round(acc/len(x),8))
    files={'initial':initial}
    report={}
    for q in QUANT:
        path=dst.with_suffix('.'+q+'.safetensors')
        files[q]=export(path,head,job,seed,a.epochs,q)
        loaded,meta=restore(path,files[q])
        report[q]=diagnose(loaded,dev)
    return dict(job=job,net=head.cfg,seed=seed,files=files,initial=init,
        history=curve,results=report,training_cpu=cpu()-z)


def verify(record,path,data,job,task,seed):
    check(record['job']==job and record['net']['arm']==task and record['seed']==seed,'run key')
    for kind,q in [('initial','base'),('fp32','fp32'),('int8','int8')]:
        head,v=restore(path.with_suffix('.'+q+'.safetensors'),record['files'][kind])
        check(v['job']==job and v['seed']==seed and v['net']==record['net'] and
              v['quant']==('fp32' if kind=='initial' else kind),'model metadata')
        expected=record['initial'] if kind=='initial' else record['results'][kind]
        check(diagnose(head,data)==expected,'adapter replay mismatch')


def fit_all(a):
    freeze()
    z=cpu()
    groups,recipe=ledger(a.ledger,a.end)
    source=dict(engine=code(),recipe=recipe,
            config={k:v for k,v in vars(a).items() if not isinstance(v,Path)})
    job=digest_cfg(source)
    a.out.mkdir(parents=True,exist_ok=True)
    config=a.out/'job.json'
    if config.exists():check(json.loads(config.read_bytes())==source,'different run')
    else:config.write_bytes(raw(source)+b'\n')
    tr,dev=map(tensors,groups)
    print('job',job,recipe['splits'],round(cpu()-z,3),flush=True)
    done={}
    for k in a.arms:
        for seed in a.seeds:
            name=k+str(seed)
            path=a.out/(name+'.json')
            if path.exists():record=json.loads(path.read_bytes())
            else:record=fit(a,k,seed,job,tr,dev,path)
            verify(record,path,dev,job,k,seed)
            tmp=path.with_suffix('.tmp')
            tmp.write_bytes(raw(record)+b'\n')
            os.replace(tmp,path)
            r=record['results']['int8']
            brief=lambda t:(t['right'],t['old'],t['n'],t['better'],t['worse'],round(t['saved'],5))
            done[name]=dict(files=record['files'],dev=r['all']['shared'],report=sha(path.read_bytes()))
            print('fit',name,round(record['training_cpu'],4),round(cpu()-z,4),
                  [brief(r[j]['shared']) for j in ('all','root','opposed','reversal')],
                  resource.getrusage(0).ru_maxrss,flush=True)
    s=dict(job=job,runs=done,session_cpu=cpu()-z,training_cpu=sum(
        json.loads((a.out/(name+'.json')).read_bytes())['training_cpu'] for name in done),
        peak_kib=resource.getrusage(0).ru_maxrss)
    (a.out/'summary.json').write_bytes(raw(s)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ledger','out'):p.add_argument(k,type=Path)
    for k,v in dict(end=448,batch=64,epochs=18,width=48,bound=4.,lr=.0025).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,default=[3491,5711,6029])
    fit_all(p.parse_args())
