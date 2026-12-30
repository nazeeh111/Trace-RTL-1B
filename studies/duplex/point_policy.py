"""A two-step editor that points to a specific gate and a second operation.

One head predicts a survival curve for the aggregate cost reduction
available from an intermediate program. The other sends messages along
the wires of *that* program and points to a location and an edit family.
A positive address is sufficient, not unique. Search completes discrete
operands and every terminal circuit faces an unrestricted semantic test.
"""
from edit_labels import (Path,raw,json,sha,np,torch,require,resource,sqlite3,Counter,
     Index,Potential,time,argparse,fee,key_for,ptr,C,HERE,Batch,SIZE,CELLS,array,
     lru_cache,code as ledger,digest,sample,zlib,prepare,entry,connect,TYPES,SITES,KINDS)
from precursor import (quality,features,parent,objects,labels,anatomy,overlap,
                       nn,F,save_file,load_file)
from safetensors import safe_open
import os

BINS=(1,3,9,27,81,243,729,2187,6561,19683,59049,177147)
ACTIONS=SITES*KINDS


def code():return sha(Path(__file__).read_bytes()+ledger().encode())


def wiring(b):
    """Logical edges are directed. Output ports have a special sink.
    Fanout to both roots is counted twice, even if they are complements.
    """
    n=len(b)
    _,nodes=anatomy(b.acts,True)
    ids=np.arange(n,dtype=np.int32)
    size=b.acts[:,1].astype(np.int32)
    first=b.acts[:,0].astype(np.int32)+4
    op=b.acts[:,4:].reshape(n,CELLS,4)
    sink=np.arange(SITES,dtype=np.int32)[None,:]==size[:,None]
    live=np.arange(SITES,dtype=np.int32)[None,:]<size[:,None]
    data=np.zeros((n,SITES,37),np.float32)
    data[:,:CELLS,:32]=nodes
    data[ids,size,32]=1.
    data[:,:,33]=np.where(live,np.arange(SITES)/np.maximum(1,size[:,None]),0.)
    a=np.zeros((n,SITES,SITES),np.float32)
    for j in range(3):
        ok=live[:,:CELLS] if j!=2 else live[:,:CELLS]&(op[:,:,0]==2)
        pin=op[:,:,1+j]
        source=(pin>>1).astype(np.int32)-first[:,None]
        row,col=np.nonzero(ok&(source>=0))
        a[row,col,source[row,col]]+=1.
        data[:,:CELLS,34+j]=ok*(pin>>1==3)
    for j in (2,3):
        source=(b.acts[:,j]>>1).astype(np.int32)-first
        p=source>=0
        a[ids[p],size[p],source[p]]+=1.
    mask=np.repeat(live[:,:,None],KINDS,axis=2)
    mask[:,:,3:6]|=sink[:,:,None]
    require(np.all(a==np.tril(a,-1)),'cycle')
    return data,a,mask


def inputs(b,seed,field,kind):
    stage='small' if kind in ('swift','blindsite','static','relabeled') else 'masks'
    x,_=features(b,seed,field,stage)
    return x


def examples(rows,part,db,table,field,kind):
    covariates=[]
    targets=[]
    pages=[]
    cases=[]
    label=[]
    parents=[]
    for j,r in enumerate(rows):
        p=parent(bytes.fromhex(r['parent']['key']),table)
        z=objects(r)
        x=inputs(z,p,field,kind)
        y=labels(r)
        covariates.append(x)
        targets.append(y)
        item=entry(db,10000*part+j)
        require(item is not None and item['parent']==r['parent'],'address ledger')
        keep=[i for i,v in item['targets']]
        require(keep==np.flatnonzero(y[:,0]>0).tolist(),'intermediate labels')
        if not keep:continue
        rows_=z.take(keep)
        pages.append(rows_.acts)
        cases.append(x[keep])
        parents.extend((j,i) for i in keep)
        for i,points in item['targets']:
            t=np.zeros(ACTIONS,np.float32)
            for h,gain,count,k in points:t[h]=gain
            require(t.max()==y[i,0],'missing best address')
            label.append(t)
    X=torch.tensor(np.stack(covariates))
    Y=torch.tensor(np.stack(targets))
    b=Batch(np.concatenate(pages),None,np.zeros((len(label),16),np.int32))
    data,a,m=wiring(b)
    q=np.stack(label)
    require((m.reshape(-1,ACTIONS)[q>0]).all(),'invalid site')
    deep=tuple(map(torch.from_numpy,(np.concatenate(cases),data,a,m)))
    return X,Y,deep,torch.tensor(q),torch.tensor(parents)


class Scaler(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.register_buffer('bias',torch.zeros(d))
        self.register_buffer('mult',torch.ones(d))

    @torch.no_grad()
    def fit(self,x):
        z=x.reshape(-1,x.shape[-1])
        self.bias.copy_(z.mean(0))
        self.mult.copy_(1/z.std(0).clamp_min(.2))

    def forward(self,x):return ((x-self.bias)*self.mult).clamp(-8.,8.)


class Editor(nn.Module):
    def __init__(self,dim,hidden,kind):
        super().__init__()
        h=hidden
        self.schema=dict(dim=dim,hidden=h,kind=kind)
        self.common=Scaler(dim)
        self.gate=Scaler(37)
        self.bins=len(BINS)
        self.register_buffer('level',torch.tensor(BINS,dtype=torch.float32))
        self.register_buffer('skew',torch.ones(self.bins))
        self.rank=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),
                                nn.Linear(h,self.bins+1))
        self.context=nn.Linear(dim,h)
        self.embed=nn.Linear(37,h)
        self.step=nn.ModuleList([nn.Linear(3*h,h) for _ in range(2)])
        self.out=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,KINDS))
        self.fixed=nn.Parameter(torch.zeros(1,SITES,KINDS))

    @torch.no_grad()
    def fit(self,X,Y,deep):
        self.common.fit(X)
        self.gate.fit(deep[1][deep[3].any(-1)])
        rate=(Y[:,:,:1]>=self.level).float().mean((0,1))
        self.skew.copy_(rate.clamp_min(.0004).rsqrt().clamp_max(32.))

    def utility(self,x,alpha=.55):
        y=self.rank(self.common(x))
        logits=y[...,:-1]-self.skew.log()
        # Integrate the learned tail in a power utility. The final
        # output is a direct estimate of per-decision log reward.
        bins=self.level.pow(alpha)
        delta=torch.diff(bins,prepend=torch.zeros_like(bins[:1]))
        est=torch.logsumexp(F.logsigmoid(logits)+delta.log(),-1)
        return est+.15*y[...,-1],y

    def locate(self,x,z,a,m,ablate=None):
        settings=self.schema['kind']
        if settings=='static':return self.fixed.expand(len(x),-1,-1).masked_fill(~m,-1.e6).flatten(1)
        y=self.common(x)
        c=self.context(y)
        if ablate=='feature' or settings=='blindsite':c=c*0.
        elif ablate=='swap':c=c.roll(1,0)
        active=m.any(-1,keepdim=True)
        h=F.silu(self.embed(self.gate(z))+c[:,None,:])*active
        if ablate!='edge' and settings!='nosend':
            fanin=a/a.sum(-1,keepdim=True).clamp_min(1.)
            fanout=a.transpose(1,2)/a.sum(1).clamp_min(1.).unsqueeze(-1)
            for step in self.step:
                v=torch.cat((h,fanin@h,fanout@h),-1)
                h=(h+F.silu(step(v)))*active
        result=self.out(h)
        if ablate=='place':
            result=(result*active).sum(1,keepdim=True)/active.sum(1,keepdim=True)
            result=result.expand_as(m)
        if ablate=='type':result=result.mean(-1,keepdim=True).expand_as(m)
        return result.masked_fill(~m,-1.e6).flatten(1)


def reward_loss(net,X,Y):
    gain=Y[...,0]
    prob,logit=net.utility(X)
    curve=(gain[...,None]>=net.level).float()
    fit=F.binary_cross_entropy_with_logits(logit[...,:-1],curve,pos_weight=net.skew,reduction='none')
    # Give families whose largest reward is tiny a say, but also train
    # on the distinction between the largest and second-largest gain.
    rank=gain.pow(.7)
    rank=rank/rank.sum(1,keepdim=True).clamp_min(1.)
    active=rank.sum(1)>0
    weight=.75+.25*torch.log1p(gain.amax(1))
    nll=-((rank*F.log_softmax(prob,1)).sum(1)*weight)[active].sum()/active.sum().clamp_min(1)
    scale=F.smooth_l1_loss(logit[...,-1],gain.log1p())
    return nll+2.*fit.mean()+.35*scale


def pointer_loss(predicted,gain):
    q=gain.pow(.7)
    q=q/q.sum(1,keepdim=True).clamp_min(1.)
    # One successful slot suffices. Pooled survival of the correct
    # edit set complements individual address supervision.
    logp=F.log_softmax(predicted,-1)
    any_success=-torch.logsumexp(logp.masked_fill(gain<=0,-1.e6),-1)
    return ((-q*logp).sum(1)+.3*any_success).mean()


@torch.inference_mode()
def diagnose(net,items):
    x,y,q,target,which=items
    order=net.utility(x)[0]
    head=quality(order.numpy(),y.numpy())
    stats={}
    for key in ('full','edge','feature','swap','place','type'):
        pred=net.locate(*q,ablate=key)
        addr=torch.argsort(pred,dim=1,descending=True,stable=True)
        gain=target.gather(1,addr).cummax(1).values
        shots=[]
        for k in [1,2,4,8]:
            v=gain[:,k-1]
            shots.append(dict(k=k,hits=int((v>0).sum()),possible=len(v),
                         frac=float((v/target.amax(1)).mean()),gain=int(v.sum())))
        stats[key]=shots
    return dict(head=head,positions=stats)


def adjusted(items,kind,rng):
    x,y,q,goal,index=items
    if kind!='relabeled':return items
    indices=torch.tensor(np.stack([rng.permutation(y.shape[1]) for _ in range(len(y))]))
    y=y[torch.arange(len(y))[:,None],indices]
    gold=goal.clone()
    # Preserve the candidate-specific support, total label count and
    # histogram of payoffs. Destroy position information, never mark
    # padding as a target.
    for j,m in enumerate(q[-1].flatten(1)):
        active=torch.where(m)[0]
        gold[j,active]=goal[j,active[rng.permutation(len(active))]]
    return x,y,q,gold,index


def store(p,net,spec):
    tmp=p.with_suffix('.tmp')
    save_file(net.state_dict(),tmp,metadata={'schema':raw(spec).decode()})
    os.replace(tmp,p)


def restore(path):
    with safe_open(path,framework='pt',device='cpu') as f:
        spec=json.loads(f.metadata()['schema'])
    require(spec['code']==code(),'different editor')
    net=Editor(**spec['model'])
    net.load_state_dict(load_file(path))
    net.eval()
    return net,spec


def train(a,cfg,kind,seed,tr,dev,output):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,y,q,g,_=adjusted(tr,kind,rng)
    t=time.process_time()
    net=Editor(x.shape[-1],a.width,kind)
    net.fit(x,y,q)
    schema=dict(model=net.schema,seed=seed,job=sha(raw(cfg)),index=cfg['source']['sampling']['index'],
               shuffle=cfg['source']['sampling']['seed'],code=code(),parameters=sum(v.numel() for v in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    initial=diagnose(net,dev)
    best=-1.
    first_step=0
    history=[]
    for step in range(1,a.epochs+1):
        rank_loss=ptr_loss=0.
        order=rng.permutation(len(x))
        ordered=rng.permutation(len(g))
        batches=1+(len(x)-1)//a.batch
        portions=np.array_split(ordered,batches)
        for j,p in enumerate(portions):
            subset=torch.tensor(order[j*a.batch:(j+1)*a.batch])
            take=torch.tensor(p)
            opt.zero_grad(set_to_none=True)
            h=reward_loss(net,x[subset],y[subset])
            s=pointer_loss(net.locate(*(v[take] for v in q)),g[take])
            (h+s).backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            rank_loss+=float(h.detach())*len(subset)
            ptr_loss+=float(s.detach())*len(take)
        report=diagnose(net,dev)
        history.append(dict(epoch=step,rank=rank_loss/len(x),ptr=ptr_loss/len(g),result=report))
        head=report['head'][:3]
        sites=report['positions']['full'][:3]
        value=sum(r['capture'] for r in head)+sum(v['frac'] for v in sites)
        if value>best:
            best=value
            first_step=step
            store(output,net,dict(schema,step=step))
        if step==1 or step%10==0:
            print(kind,seed,step,round(rank_loss/len(x),4),round(ptr_loss/len(g),4),
               [(h['hit'],h['saved']) for h in head],[r['hits'] for r in sites],
               round(time.process_time()-t,4),flush=True)
    return dict(schema=schema,weights=sha(output.read_bytes()),initial=initial,steps=history,
                selected=first_step,training_s=time.process_time()-t)


def go(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.process_time()
    index,spec,parts=prepare(a)
    db=sqlite3.connect(a.sites.resolve().as_uri()+'?mode=ro',uri=True)
    require(db.execute('select spec from setup where id=0').fetchone()[0]==raw(spec),'incorrect site ledger')
    row_ids=list(db.execute('select idx,data from sites order by idx'))
    labels=[]
    for j,data in row_ids:
        r=json.loads(zlib.decompress(data))
        del r['cpu']
        labels.append([j,sha(raw(r))])
    require(len(labels)==sum(map(len,parts)),'missing supervised edits')
    cfg=dict(code=code(),source=spec,labels=sha(raw(labels)),settings=
             {k:v for k,v in vars(a).items() if not isinstance(v,Path)})
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    recipe=out/'job.json'
    if recipe.exists():require(json.loads(recipe.read_bytes())==cfg,'changed run')
    else:recipe.write_bytes(raw(cfg)+b'\n')
    field=Potential.make(index)
    print('start',sha(raw(cfg)),overlap(parts),round(time.process_time()-t,3),flush=True)
    history={}
    data={}
    for kind in a.kinds:
        group=kind in ('swift','blindsite','static','relabeled')
        if group not in data:
            data[group]=[examples(rows,j,db,index,field,kind) for j,rows in enumerate(parts)]
            print('loaded',[(len(x),len(g)) for x,y,q,g,k in data[group]],round(time.process_time()-t,3),flush=True)
        tr,dev=data[group]
        for seed in a.seeds:
            name=kind+str(seed)
            output=out/(name+'.safetensors')
            report=out/(name+'.json')
            if report.exists():record=json.loads(report.read_bytes())
            else:record=train(a,cfg,kind,seed,tr,dev,output)
            net,meta=restore(output)
            chosen=record['steps'][record['selected']-1]['result']
            require(meta['step']==record['selected'] and meta['job']==sha(raw(cfg)) and
              sha(output.read_bytes())==record['weights'] and diagnose(net,dev)==chosen,'restore')
            tmp=report.with_suffix('.writing')
            tmp.write_bytes(raw(record)+b'\n')
            os.replace(tmp,report)
            history[name]=dict(sha=record['weights'],step=record['selected'],result=chosen)
            print('selected',name,record['selected'],record['weights'][:16],
              [(r['hit'],r['saved']) for r in chosen['head'][:3]],
              [(k,p[0]['hits'],p[2]['hits']) for k,p in chosen['positions'].items()],
              round(time.process_time()-t,3),resource.getrusage(0).ru_maxrss,flush=True)
    db.close()
    (out/'summary.json').write_bytes(raw(dict(recipe=cfg,results=history,cpu=time.process_time()-t,
            peak_kib=resource.getrusage(0).ru_maxrss))+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('index','db','sites','out'):p.add_argument(k,type=Path)
    for k,v in dict(train=512,dev=96,batch=16,width=48,epochs=30,lr=.003).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--tail',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=[991,2539,8473])
    kinds=['swift','relabeled','static','blindsite','nosend','mask']
    p.add_argument('--kinds',nargs='+',choices=kinds,default=kinds)
    go(p.parse_args())
