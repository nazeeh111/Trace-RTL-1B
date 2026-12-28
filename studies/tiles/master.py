"""Train shared-program synthesis by differentiating exact union costs.

There are no teacher actions in the expectation objective. Oracle
responses are used only in the imitation control and diagnostics.
Every model is trained from a seeded random initialization.
"""
from hard import (torch,np,math,cpu,table,discrete,maximize,Relation,domains,design,
              Solver,STYLES,SHAPES,Path,restore,load,require,library,sha,raw,
              random,fixed,factor,expectation,argparse,code as decoder)
from field import F,nn,read_model,write_model
from basis import ORDERS,low,costs,Counter,resource,time
from audit import write
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+decoder().encode())


def row(r,lib,split='base'):
    values=restore(r)
    # Shape is assigned independently of price. Even the two cases AH
    # and BH can be made simultaneously universal by H = A xor B.
    rng=random.Random('synth.1.'+split+r['digest'])
    mode=rng.choice(STYLES)
    shape=rng.choice(SHAPES)
    rel=Relation(values,mode)
    x=design(values,r['width'],rel,shape)
    edges=domains(rel,shape)
    vals,idx,w=rel.solve(lib,[shape+k for k in ORDERS])
    j=int(vals.argmin())
    masks=tuple(map(int,costs(lib)[0][idx[j]]))
    codes=tuple(map(low,map(int,w[j])))
    instructions=rel.bind(shape,masks,codes)
    teach=np.array([[z,*inst[1:]] for z,inst in zip(codes,instructions,strict=True)],np.int64)
    return x,edges,teach,np.array([int(vals[j])],np.int64)


def dataset(a):
    b=load(a.book)
    lib=library()
    parts=[]
    stamp=[]
    for label,count in [('train',a.train),('selection',a.valid)]:
        data=[]
        for r in b['parts'][label][:count]:
            data.append(row(r,lib))
            stamp.append(r['digest'])
        require(len(data)==count>0,'missing cases')
        parts.append(data)
    return *parts,sha(raw(stamp))


def groups(rows,a,i,train):
    bags=defaultdict(list)
    for item in rows:bags[len(item[0])].append(item)
    rng=random.Random(231*a.seed+i)
    todo=[]
    for group in bags.values():
        if train:rng.shuffle(group)
        for k in range(0,len(group),a.batch):todo.append(group[k:k+a.batch])
    if train:rng.shuffle(todo)
    for g in todo:
        x,mask,y,c=map(np.stack,zip(*g,strict=True))
        yield torch.from_numpy(x),factor(torch.from_numpy(mask.astype(np.int32))),torch.from_numpy(y),torch.from_numpy(c[:,0])


def measure(model,batch,price,a,train):
    x,allowed,y,bound=batch
    n=len(x)
    logits,p,_,history=model(x,allowed,history=train and a.lesson=='cost') if model else fixed(x,allowed,rounds=a.rounds)
    predicted=expectation(p).sum(1)
    if a.lesson=='imitate':
        key=y[...,0]
        gold=torch.cat([(key>>4).unsqueeze(-1),y&15],-1)
        t=logits[:,:,:4].gather(-1,gold[:,:,:1]).squeeze(-1)
        f=logits[:,:,4:].view(*key.shape,4,16)
        score=f.gather(-1,gold[:,:,1:,None]).squeeze(-1).sum(-1)
        # Supervised factor cross-entropy. Penalize infeasible choices
        # during imitation too, even though inference masks them.
        loss=(logits[:,:,:4].logsumexp(-1)+f.logsumexp(-1).sum(-1)-score-t).mean()
    elif a.lesson=='diversity':
        # Proxy: number of different table entries, with each entry
        # charged the same amount regardless of hardware cost.
        loss=(1.-(1.-p).prod(2)).sum((1,2)).mean()
    else:
        loss=predicted.mean()
        for z in history:loss=loss+.12*expectation(z).sum(1).mean()
    with torch.no_grad():
        actions=maximize(logits,allowed)
        g=discrete(actions,price)
        teacher=discrete(y,price)
        require(torch.equal(teacher,bound),'certificate')
        terms=Counter(n=n,loss=loss.item()*n,soft=float(predicted.sum()),hard=int(g.sum()),
                   reference=int(bound.sum()),better=int((g<bound).sum()),worse=int((g>bound).sum()),
                   novel=int((actions!=y).any(2).any(1).sum()),slots=int(y.numel()/4))
    return loss,terms


def one(model,optimizer,rows,a,i):
    t=cpu()
    if model:model.train(optimizer is not None)
    price=table(library().cost)
    total=Counter()
    with torch.set_grad_enabled(optimizer is not None):
        for batch in groups(rows,a,i,optimizer is not None):
            if optimizer:optimizer.zero_grad(set_to_none=True)
            loss,stats=measure(model,batch,price,a,optimizer is not None)
            if optimizer:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
                optimizer.step()
            total.update(stats)
    return dict(total,cpu=cpu()-t)


def info(r):
    return [round(r[k]/r['n'],3) for k in ('soft','hard','reference')]+[
                r[k] for k in ('better','worse','novel','n')]


def fit(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tick=cpu()
    wall=time.monotonic()
    x,v,signature=dataset(a)
    cfg=dict(code=code(),stamp=signature,**{k:v for k,v in vars(a).items() if k not in ('book','out','stop')})
    model=Solver(a.width,a.depth,a.rounds)
    size=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    a.out.mkdir(exist_ok=True,parents=True)
    ck=a.out/'resume.pt'
    log=[]
    if ck.exists():
        data=torch.load(ck,weights_only=True,map_location='cpu')
        require(data['cfg']==cfg,'changed training configuration')
        log=data['log']
        optimizer.load_state_dict(data['optimizer'])
        model.load_state_dict(data['model'])
        torch.random.set_rng_state(data['random'])
    else:write_model(model,a.out/'initial.safetensors',cfg)
    print('start',signature,a.lesson,size,len(x),len(v),len(log),round(cpu()-tick,2),flush=True)
    anchor=one(None,None,v,a,0)
    print('control',info(anchor),flush=True)
    for i in range(len(log),a.epochs):
        for group in optimizer.param_groups:
            group['lr']=a.lr*(.08+.92*math.cos(i*math.pi*.5/a.epochs)**2)
        tr=one(model,optimizer,x,a,i)
        test=one(model,None,v,a,i)
        log.append(dict(epoch=i,training=tr,validation=test))
        print(i,info(tr),info(test),round(tr['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=ck.with_suffix('.partial')
        torch.save(dict(cfg=cfg,log=log,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        random=torch.random.get_rng_state()),tmp)
        tmp.replace(ck)
        if i+1==a.stop:return
    for k in ('last','int8'):write_model(model,a.out/(k+'.safetensors'),cfg,k=='int8')
    checks={}
    for name in ('initial','last','int8'):
        p=a.out/(name+'.safetensors')
        net,metadata=read_model(p)
        require(metadata['meta']==cfg,'reloading mismatch')
        checks[name]=dict(score=one(net,None,v,a,a.epochs),sha=sha(p.read_bytes()))
    print('checks',{k:info(v['score']) for k,v in checks.items()},flush=True)
    write(a.out/'scores.json',dict(config=cfg,log=log,checks=checks,anchor=anchor,parameters=size,
                     cpu=cpu()-tick,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--lesson',choices=('cost','imitate','diversity'),default='cost')
    for k,v in dict(train=1024,valid=192,width=96,depth=3,rounds=2,seed=1237,
                    epochs=18,batch=24,lr=.002,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
