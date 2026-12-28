"""Train a cost-to-go network from scratch with bit-exact epoch resume."""
from spin import (Network,expand,publish,restore,energy,code as network,np,torch,F,sha,raw,
                  Path,require,bits,time)
from moments import (database,load,unpack,resource,Counter,argparse)
from audit import write
import random,math


def code():return sha(Path(__file__).read_bytes()+network().encode())


def section(db,book,part,size):
    buckets={}
    parents=book['parts'][part][:size]
    checks=[]
    for i,r in enumerate(parents):
        hit=db.execute('select parent,item from attempts where fold=? and idx=?',(part,i)).fetchone()
        require(hit and hit[0]==r['digest'],'incomplete features')
        checks.append(sha(hit[1]))
        for u,x,t,pair in unpack(hit[1]):
            buckets.setdefault(len(x),[]).append((x,t))
    data={}
    for n,v in sorted(buckets.items()):
        x,t=zip(*v)
        data[n]=(torch.tensor(np.stack(x),dtype=torch.float32),
                 torch.tensor(np.stack(t),dtype=torch.float32),torch.from_numpy(bits(n)))
    return data,sha(raw(checks))


def batches(groups,a,j,train):
    rng=random.Random(a.seed+117*j)
    table=[]
    for n,(x,y,signs) in groups.items():
        order=list(range(len(y)))
        if train:rng.shuffle(order)
        chunk=max(8,min(a.batch,a.edges//(n*n)))
        for at in range(0,len(order),chunk):table.append((n,order[at:at+chunk]))
    if train:rng.shuffle(table)
    for n,ids in table:
        x,y,signs=groups[n]
        yield x[ids],y[ids],signs


def objective(pred,y,x,mode):
    pm=pred.mean(1,keepdim=True)
    ym=y.mean(1,keepdim=True)
    delta=(x[:,0,0,49]*4.-1.)[:,None]
    ll=F.log_softmax(-pred,dim=-1)
    if mode=='imitate':
        target=(y==y.amin(1,keepdim=True)).float()
        return -(ll*target/target.sum(1,keepdim=True)).sum(1).mean()
    reg=F.smooth_l1_loss(pred-pm,y-ym)
    bias=F.smooth_l1_loss(pm/delta,ym/delta)
    weight=F.softmax(-y,dim=1)
    cross=F.kl_div(ll,weight,reduction='batchmean')
    return reg+.35*cross+.35*bias


def epoch(net,opt,group,a,j):
    fit=opt is not None
    net.train(fit)
    total=Counter()
    for x,y,s in batches(group,a,j,fit):
        if fit:opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(fit):
            params=net(x)
            p=expand(params,s)
            mode=a.lesson if fit else 'price'
            loss=objective(p,y,x,mode)
            require(torch.isfinite(loss).item(),'unstable loss')
            if fit:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            n=len(y)
            p=p.detach()
            centered=y-y.mean(1,keepdim=True)
            optimum=y.amin(1)
            actual=y[torch.arange(n),p.argmin(1)]
            regret=actual-optimum
            wide=int(len(s)>=16)
            total.update(n=n,loss=loss.item()*n,scores=y.numel(),
                         var=centered.square().mean(1).sum().item(),
                         error=(p-p.mean(1,keepdim=True)-centered).square().mean(1).sum().item(),
                         gap=regret.sum().item(),baseline=(y[:,0]-optimum).sum().item(),
                         exact=(regret==0).sum().item(),hard=n*wide,
                         hardgap=regret.sum().item()*wide,hardbase=(y[:,0]-optimum).sum().item()*wide)
            if not fit and total['n']==n:
                calc=energy((params[0][0].item(),params[1][0].numpy()),s.numpy())
                require(np.max(np.abs(calc-p[0].numpy()))<.002,'vectorized scorer disagreement')
    total['loss']/=total['n']
    total['explained']=1.-total['error']/max(1e-9,total['var'])
    return dict(total)


def report(stats):
    return [round(stats[k],4) for k in ('loss','explained','gap','baseline','exact','n','hardgap','hardbase')]


def train(a):
    tick=time.process_time()
    t0=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    db=database(book,a.features)
    data,key=section(db,book,'train',a.train)
    valid,key2=section(db,book,'selection',a.valid)
    if a.lesson=='shuffled':
        r=random.Random(a.seed+786)
        for n,(x,y,s) in data.items():
            idx=list(range(len(y)))
            r.shuffle(idx)
            data[n]=(x,y[idx],s)
    net=Network(a.width,a.depth,a.latent,a.mode)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('book','features','out','stop')}
    cfg.update(engine=code(),manifest=sha(raw(book)),train_hash=key,validation_hash=key2,
               parameters=sum(p.numel() for p in net.parameters()))
    sig=sha(raw(cfg))
    print('training',sig,cfg['parameters'],a.train,a.lesson,a.latent,flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    state=a.out/'state.pt'
    scores=a.out/'scores.json'
    rows=[]
    if state.exists():
        z=torch.load(state,map_location='cpu',weights_only=True)
        require(z['cfg']==cfg,'changed protocol')
        net.load_state_dict(z['weights'])
        opt.load_state_dict(z['optimizer'])
        rows=z['records']
    else:publish(net,a.out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for j in range(len(rows),a.epochs):
        rate=a.lr*(.15+.85*(.5+.5*math.cos(math.pi*j/a.epochs)))
        for g in opt.param_groups:g['lr']=rate
        train_stats=epoch(net,opt,data,a,j)
        summary=epoch(net,None,valid,a,j)
        rec=dict(epoch=j,lr=rate,train=train_stats,valid=summary,cpu=time.process_time()-tick,
                 wall=time.monotonic()-t0,peak_kib=resource.getrusage(0).ru_maxrss)
        rows.append(rec)
        torch.save(dict(cfg=cfg,weights=net.state_dict(),optimizer=opt.state_dict(),records=rows),
                   a.out/'state.partial')
        (a.out/'state.partial').replace(state)
        write(scores,dict(cfg=cfg,logs=rows))
        print(j,round(train_stats['loss'],4),report(summary),round(rec['cpu'],3),rec['peak_kib'],flush=True)
        tick=time.process_time();t0=time.monotonic()
        if a.stop==j+1:break
    if len(rows)==a.epochs:
        for k in ('last','int8'):
            publish(net,a.out/(k+'.safetensors'),dict(cfg=cfg,epoch=a.epochs-1),k=='int8')
        checks={}
        for k in ('initial','last','int8'):
            path=a.out/(k+'.safetensors')
            actor,header=restore(path)
            require(header['meta']['cfg']==cfg,'version mismatch')
            result=epoch(actor,None,valid,a,a.epochs-1)
            if k=='last':require(result==rows[-1]['valid'],'replay mismatch')
            checks[k]=dict(sha=sha(path.read_bytes()),results=result)
        write(scores,dict(cfg=cfg,logs=rows,checkpoints=checks,audit_cpu=time.process_time()-tick,
                          audit_wall=time.monotonic()-t0))
        print('checks',{k:report(v['results']) for k,v in checks.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','features','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['triples','pairs'],default='triples')
    p.add_argument('--lesson',choices=['price','imitate','shuffled'],default='price')
    p.add_argument('--lr',type=float,default=.002)
    for k,v in dict(seed=431,epochs=20,train=6144,valid=288,width=48,depth=2,latent=4,
                    batch=96,edges=3800,stop=0).items():p.add_argument('--'+k,type=int,default=v)
    train(p.parse_args())
