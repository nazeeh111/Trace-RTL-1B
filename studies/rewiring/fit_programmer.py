"""Train a generative substitution policy with or without counterexamples."""
from programmer import (Rewrite,save,load,code as model,require,np,torch,nn,F,Counter,
              pack,raw,sha,Path,bits)
import json
from cone_data import dataset,arguments,cpu,time,random,resource,argparse,math


def code():return sha(Path(__file__).read_bytes()+model().encode())


def policy(out,a):
    z,admit,local,future,impl,miss,mask=out
    return z+.24*admit+1.6*((1-a.delayed)*local+a.delayed*future)+a.weight*impl


def objective(out,rows,sel,a,rng):
    z,admit,local,future,impl,miss,mask=out
    targets=torch.from_numpy(np.concatenate([ex.targets[idx] for ex,idx in zip(rows,sel,strict=True)]))
    amount,possible,delta,after,seen,bill,slack=targets.T
    truth=possible>0
    support=torch.from_numpy(bits(np.concatenate([ex.support[idx] for ex,idx in zip(rows,sel,strict=True)]),mask.shape[1]))
    if a.scramble:
        # Remove the identity of a failed instruction without changing
        # the number of violations on the candidate.
        for j in set(mask.sum(1).tolist()):
            idx=mask.sum(1)==j
            perm=list(range(j))
            rng.shuffle(perm)
            support[idx,:j]=support[idx,:j][:,perm]
    errors=F.binary_cross_entropy_with_logits(miss,1-support,reduction='none')
    counterexamples=errors[mask].mean()
    correct=F.binary_cross_entropy_with_logits(admit,possible,pos_weight=admit.new_tensor(8.))
    reward=delta*(1-a.delayed)+after*a.delayed
    if truth.any():
        quality=F.smooth_l1_loss(local[truth],delta[truth],beta=.2)
        quality=quality+a.delayed*F.smooth_l1_loss(future[truth],after[truth],beta=.2)
    else:quality=z.new_zeros(())
    goal=reward
    cost=z.new_zeros(())
    measured=seen.bool()
    if a.weight and measured.any():
        price=bill-.7*F.relu(.04-slack)-.15*(slack<0)
        if a.shuffle:
            pos=torch.where(measured)[0].tolist()
            alt=pos.copy()
            rng.shuffle(alt)
            price[pos]=price[alt]
        cost=F.smooth_l1_loss(impl[measured],price[measured],beta=.2)
        goal=reward+a.weight*torch.where(measured,price,0.)
    total=z.new_zeros(())
    offset=0
    for idx in sel:
        sl=slice(offset,offset+len(idx))
        offset+=len(idx)
        y=truth[sl]
        if not y.any():continue
        # Soft distillation over *all* winning edges, including less
        # obvious assignments that require reprogramming unrelated pins.
        target=(a.sharp*goal[sl]).masked_fill(~y,-1.e4).softmax(0)
        total=total-(target*z[sl].log_softmax(0)).sum()-torch.special.entr(target).sum()
    return total/len(rows)+correct*.65+quality+.55*a.weight*cost+a.failure*counterexamples


def stats(pred,rows,z):
    k=0
    for row in rows:
        y=row.targets
        p=pred[k:k+len(y)]
        k+=len(y)
        if not row.root:continue
        order=np.argsort(-p,kind='stable')
        ok=y[:,1]>0
        z.update(n=1,available=int(ok.any()),improvable=int((ok&(y[:,2]>0)).any()),
                  top=int(ok[order[0]]),delayed=int((y[:,3]>y[:,2]).any()),
                  oracle=float(max(0.,y[ok,2].max())) if ok.any() else 0.)
        for u in (1,3,8,16):
            hit=order[:u][ok[order[:u]]]
            if not len(hit):continue
            z['hit'+str(u)]+=1
            z['win'+str(u)]+=int((y[hit,2]>0).any())
            z['delta'+str(u)]+=max(0.,float(y[hit,2].max()))
            z['after'+str(u)]+=max(0.,float(y[hit,3].max()))


def epoch(net,opt,data,j,a):
    t=cpu()
    train=opt is not None
    net.train(train)
    rng=random.Random(31013*a.seed+j)
    items=data.copy() if train else [r for r in data if r.root]
    if train:rng.shuffle(items)
    z=Counter()
    size=a.batch if train else 4
    total=0.
    with torch.set_grad_enabled(train):
        for i in range(0,len(items),size):
            rows=items[i:i+size]
            sel=[x.choose(a.negatives if train else 0,rng) for x in rows]
            out=net(*pack(rows,sel))
            value=objective(out,rows,sel,a,rng)
            require(torch.isfinite(value),'unstable objective')
            if train:
                opt.zero_grad(set_to_none=True)
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.2,error_if_nonfinite=True)
                opt.step()
            else:stats(policy(out,a).numpy(),rows,z)
            total+=value.item()*len(rows)
    return dict(loss=total/len(items),stats=dict(z),cpu=cpu()-t)


def short(y):
    r=Counter(y['stats'])
    return [round(r[k]/r['n'],4) for k in ('available','improvable','top','win1','hit3','win3','hit8',
                'win8','delta1','delta3','delta8','after8','oracle')]


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start=cpu()
    wall=time.monotonic()
    tr,dev,sig,total=dataset(a)
    model=Rewrite(a.width,a.layers,a.inputs)
    cfg=dict(engine=code(),dataset=sig,counts=total,params=sum(p.numel() for p in model.parameters()),
            **{k:v for k,v in vars(a).items() if k not in ('out','book','rollouts','observed','until')})
    print(sha(raw(cfg)),len(tr),len(dev),total,cfg['params'],round(cpu()-start,2),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/'state.pt'
    history=[]
    if cp.exists():
        rec=torch.load(cp,map_location='cpu',weights_only=True)
        require(rec['cfg']==cfg,'checkpoint changed')
        model.load_state_dict(rec['model'],strict=True)
        opt.load_state_dict(rec['optimizer'])
        history=rec['history']
        torch.set_rng_state(rec['rng'])
        print('resume',len(history),flush=True)
    else:save(a.out/'initial.safetensors',model,cfg)
    for j in range(len(history),a.epochs):
        opt.param_groups[0]['lr']=a.lr*(.58+.42*math.cos(math.pi*j/a.epochs))
        fit=epoch(model,opt,tr,j,a)
        test=epoch(model,None,dev,j,a)
        print(j,round(fit['loss'],4),short(test),round(fit['cpu'],2),round(test['cpu'],2),flush=True)
        history.append(dict(fit=fit,validation=test))
        out=dict(cfg=cfg,history=history,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        tmp=cp.with_suffix('.tmp')
        torch.save(out,tmp)
        tmp.replace(cp)
        if j+1==a.until:return
    report={}
    for k in ('initial','last','int8'):
        file=a.out/(k+'.safetensors')
        if k!='initial':save(file,model,cfg,k=='int8')
        net,meta=load(file)
        require(meta['training']==cfg,'metadata changed')
        summary=epoch(net,None,dev,a.epochs,a)
        report[k]=dict(sha=sha(file.read_bytes()),test=summary)
        print(k,short(summary),flush=True)
    rec=dict(config=cfg,history=history,checks=report,peak=resource.getrusage(0).ru_maxrss,
              cpu=cpu()-start,wall=time.monotonic()-wall)
    (a.out/'metrics.json').write_bytes(raw(rec)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--inputs',default='full')
    p.add_argument('--scramble',action='store_true')
    p.add_argument('--shuffle',action='store_true')
    for k,v in dict(seed=2319,width=48,layers=3,epochs=20,lr=.0035,sharp=2.2,delayed=.45,weight=0.,
                     failure=1.,negatives=112,batch=9,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(arguments(p))
