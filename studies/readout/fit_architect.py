"""Train the joint policy and its controlled ablations from scratch."""
from architect import (MachinePolicy,PATHS,batch,predict,raw,sha,save,load,cpu,require,Counter,
                  Path,torch,np,nn,F,code as neural)
from tensors import dataset,args,argparse,resource,random
import time,math


def code():return sha(Path(__file__).read_bytes()+neural().encode())


def labels(designs,indices):
    cost=[]
    where=[]
    labels=[]
    measures=[]
    base=0
    for d,idx in zip(designs,indices,strict=True):
        subset=np.searchsorted(idx,d.alternate)
        require(np.array_equal(idx[subset],d.alternate),'missing continuation')
        where.append(subset+base)
        cost.append(d.root[idx])
        labels.append(d.table)
        base+=len(idx)
    offset=0
    for d in designs:
        keys={int(k):offset+j for j,k in enumerate(d.alternate)}
        measures.extend((keys[k],j,x,slack) for k,j,x,slack in d.outcomes)
        offset+=len(d.alternate)
    return [torch.from_numpy(np.concatenate(v)) for v in (cost,where,labels)],measures


def divergence(price,logits,temperature):
    p=F.softmax(-price/temperature,dim=-1)
    return -(p*logits.log_softmax(-1)).sum(-1)-torch.special.entr(p).sum(-1)


def loss(root,logits,truth,mapped,sizes,a,rng):
    fee,discount,confidence=root.unbind(1)
    charges,where,targets=truth
    ok,cost,score,area,slack=logits.unbind(1)
    y=targets>=0
    if a.randomized:
        # Permute the consequences of all nonempty commands as units.
        # Leave the observation at the empty command intact.
        order=torch.tensor([0,*list(1+rng.permutation(len(PATHS)-1))])
        targets=targets[:,order]
        y=targets>=0
    def criterion(x,z):return F.smooth_l1_loss(x,z,beta=.24)
    before=criterion(fee,(charges-36)/6)
    kd=torch.stack([divergence(x,p,a.temp) for x,p in zip(charges.split(sizes),
                                                confidence.split(sizes),strict=True)]).mean()
    plain=before+.45*kd
    if not a.future and not a.hardware:return plain
    # Predict costs only on feasible responses, and train failure
    # predictions even for proposals which cannot be synthesized.
    delta=(targets-targets[:,:1])/6
    credit=criterion(cost[y],delta[y])
    view=targets.masked_fill(~y,1.e4)
    expected=criterion(discount[where],(view.min(1).values-targets[:,0])/6)
    feasible=F.binary_cross_entropy_with_logits(ok,y.float())
    rank=divergence(view,score,a.temp).mean()
    physical=ok.new_zeros(())
    if mapped and a.hardware:
        v=torch.tensor(mapped,dtype=torch.float32)
        i,j=v[:,:2].long().T
        z=v[:,2:]
        if a.shuffled:z=z[rng.permutation(len(z))]
        physical=criterion(area[i,j],z[:,0])+criterion(slack[i,j],z[:,1])
    return plain+a.future*(.35*expected+credit+.45*rank+.6*feasible)+a.hardware*physical


def epoch(net,opt,data,a,j):
    start=cpu()
    local=data.copy()
    rng=np.random.default_rng(a.seed*31+j)
    rng.shuffle(local)
    net.train()
    total=0.
    for i in range(0,len(local),a.batch):
        samples=local[i:i+a.batch]
        idx=[x.sample(rng,a.menu) for x in samples]
        x=batch(samples,idx)
        targets,mapped=labels(samples,idx)
        y,t=net(*x,targets[1])
        objective=loss(y,t,targets,mapped,list(map(len,idx)),a,rng)
        require(torch.isfinite(objective),'training divergence')
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        total+=objective.item()*len(samples)
    return dict(loss=total/len(local),cpu=cpu()-start)


@torch.inference_mode()
def validate(net,data,a,complete=False):
    # Root scores may use every legal decoder. Joint scores use precisely
    # the rows whose counterfactual commands have complete labels here.
    # Blind end-to-end synthesis is a separate, more demanding test.
    net.eval()
    z=Counter()
    t=cpu()
    for q in data:
        ids=np.arange(q.size()) if complete else np.sort(q.alternate)
        where=np.searchsorted(ids,q.alternate)
        roots=[]
        predictions=[]
        for offset in range(0,len(ids),256):
            idx=ids[offset:offset+256]
            ys=np.flatnonzero((where>=offset)&(where<offset+len(idx)))
            take=where[ys]-offset
            x=batch([q],[idx])
            # Keep one row when only evaluating the root head in a tile.
            out,v=net(*x,torch.from_numpy(take if len(take) else np.array([0])))
            roots.append(out)
            if len(take):predictions.append((ys,v))
        root=torch.cat(roots)
        which=np.concatenate([u for u,v in predictions]).argsort()
        terms=torch.cat([v for u,v in predictions])[which]
        score=predict(root[where],terms,a).numpy()
        if a.future==0:score[:,1:]=np.inf
        old=float(q.root.min())
        true=q.table
        possible=np.where(true<0,np.inf,true)
        target=float(possible.min())
        choice=(root[:,0]-.20*root[:,2]).argmin().item()
        z.update(n=1,root_gap=float(q.root[ids[choice]]-old),
            root_hit=bool(q.root[ids[choice]]==old),opportunity=bool(target<old),
            best=float(old-target),opt=float(target))
        for k in np.unique(q.enc):
            subset=q.enc[q.alternate]==k
            floor=q.root[q.enc==k].min()
            attainable=possible[subset].min()
            chosen=score[subset].ravel().argsort(kind='stable')
            z.update(encodings=1,conditional_target=bool(attainable<floor))
            for lim in (1,3,16):
                val=possible[subset].ravel()[chosen[:lim]].min()
                z.update({str(lim)+'.conditional':bool(val<floor)})
        rank=score.ravel().argsort(kind='stable')
        for limit in (1,3,16):
            tag=str(limit)
            p=float(possible.ravel()[rank[:limit]].min())
            z.update({tag+'.valid':math.isfinite(p),tag+'.hit':p==target,tag+'.win':p<old,
                       tag+'.gain':max(0.,float(old)-p)})
    return dict(complete=complete,cpu=cpu()-t,stats={k:float(v) for k,v in z.items()})


def summary(x):
    c=x['stats']
    return [round(c[k]/c['n'],4) for k in ('root_hit','root_gap','opportunity','1.valid','1.hit',
                   '1.win','3.win','16.win','1.gain','3.gain','16.gain','best','1.conditional','3.conditional','16.conditional','conditional_target')]


def run(a):
    t=cpu()
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    fit,val,counts,sig=dataset(a)
    net=MachinePolicy(a.width,a.mode,a.hidden)
    meta=dict(trainer=code(),parents=sig,counts=counts,params=sum(v.numel() for v in net.parameters()),
              **{k:v for k,v in vars(a).items() if k not in ('out','data','book','maps','until')})
    print(sha(raw(meta)),meta['params'],counts,round(cpu()-t,4),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.008)
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/'checkpoint.pt'
    hist=[]
    if checkpoint.exists():
        cur=torch.load(checkpoint,weights_only=True,map_location='cpu')
        require(cur['meta']==meta,'changed checkpoint')
        opt.load_state_dict(cur['opt'])
        net.load_state_dict(cur['net'])
        torch.set_rng_state(cur['rng'])
        hist=cur['hist']
        print('resume',len(hist),flush=True)
    else:save(a.out/'initial.safetensors',net,meta)
    for j in range(len(hist),min(a.until or a.epochs,a.epochs)):
        opt.param_groups[0]['lr']=a.lr*(.6+.4*math.cos(j*math.pi/a.epochs))
        values=epoch(net,opt,fit,a,j)
        metric=validate(net,val,a)
        hist.append(dict(train=values,valid=metric))
        print(j,round(values['loss'],4),summary(metric),round(values['cpu'],4),round(metric['cpu'],4),
                       resource.getrusage(0).ru_maxrss,flush=True)
        tmp=checkpoint.with_suffix('.incomplete')
        torch.save(dict(meta=meta,net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),hist=hist),tmp)
        tmp.replace(checkpoint)
    if len(hist)<a.epochs:return
    checks={}
    for key in ('initial','last','int8'):
        f=a.out/(key+'.safetensors')
        if key!='initial':save(f,net,meta,signed=key=='int8')
        alt,info=load(f)
        require(info['training']==meta,'header')
        v=validate(alt,val,a,True)
        print(key,summary(v),round(v['cpu'],3),flush=True)
        checks[key]=dict(sha=sha(f.read_bytes()),validation=v)
    report=dict(config=meta,history=hist,checks=checks,cpu=cpu()-t,wall=time.monotonic()-start,
           peak=resource.getrusage(0).ru_maxrss)
    (a.out/'metrics.json').write_bytes(raw(report)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',default='joint')
    for k in ('shuffled','randomized'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(seed=14621,width=64,hidden=32,epochs=22,menu=44,batch=8,lr=.0022,
                  until=0,failure=1.7,future=1.,hardware=0.,temp=1.6).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(args(p))
