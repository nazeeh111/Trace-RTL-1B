"""Learn state representations and dataflow edges from feasible alternatives.

The continuation lesson retains the opportunity cost of every orientation.
The imitation and permutation controls use the same network and parents.
"""
from gauge import (raw,json,Path,sha,score,inputs,Generator,nn,F,torch,db_open,WIRES,
                   publish,restore,original,np,require,read,code as model,math,digits)
from teach import load,config,Counter,cpu,time,zlib,resource,random,argparse
from audit import write
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+model().encode())


def record(r,t):
    w=r['width']
    values=original(r)
    x=inputs(values,w)
    phases=[]
    wc=[]
    order=[]
    cost=[]
    edge=[]
    for q in t['options']:
        phases.append(digits(q['bits'],len(values)))
        choices=q['options']
        cost.append(score(choices[0][2])/w)
        menu=np.full(len(WIRES)+1,100.,np.float32)
        seq=np.zeros(6,dtype=np.float32)
        # With unmeasured actions use a censored likelihood over the
        # observed support. Never assign them an artificial area.
        for k,p,v in choices:
            menu[k]=min(menu[k],score(v)/w)
            if k<len(WIRES):seq[p]+=math.exp(-(score(v)-score(choices[0][2]))/w)
        wc.append(menu)
        order.append(seq/max(seq.sum(),.00001))
        edge.append(q['prices'])
    return tuple(np.array(a,dtype=np.float32) for a in
                    (x,phases,cost,wc,order,edge))


def fetch(a):
    b=load(a.book)
    d=db_open(a.data)
    cfg=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(cfg==config(b,argparse.Namespace(**cfg)),'different teacher')
    signature=[]
    groups=[]
    for fold,n in (('train',a.train),('selection',a.valid)):
        items=[]
        for i,r in enumerate(b['parts'][fold][:n]):
            rec=d.execute('select item from attempts where parent=? and fold=? and idx=?',
                              (r['digest'],fold,i)).fetchone()
            require(rec,'missing '+fold+' '+str(i))
            t=json.loads(zlib.decompress(rec[0]))
            require(t['digest']==r['digest'],'changed relation')
            signature.append([r['digest'],sha(raw(t['options']))])
            items.append(record(r,t))
        require(len(items)==n,'truncated split')
        groups.append(items)
    return *groups,sha(raw(signature))


def groups(rows,a,j,fit):
    bins=defaultdict(list)
    for row in rows:bins[(len(row[0]),len(row[1]))].append(row)
    todo=[]
    rng=random.Random(a.seed+317*j)
    for lst in bins.values():
        if fit:rng.shuffle(lst)
        for k in range(0,len(lst),a.batch):todo.append(lst[k:k+a.batch])
    if fit:rng.shuffle(todo)
    for group in todo:
        batch=[torch.from_numpy(np.stack(v)) for v in zip(*group,strict=True)]
        if fit and a.lesson=='shuffled':
            # Shuffle the signs against prices within each problem.
            # Also shuffle the wiring supervision between like-sized parents.
            b,n=batch[1].shape[:2]
            rows=torch.arange(b)
            rand=torch.rand(b,n).argsort(-1)
            for k in range(2,len(batch)):batch[k]=batch[k][rows[:,None],rand]
            perm=torch.randperm(b)
            for k in range(3,len(batch)):batch[k]=batch[k][perm]
        yield batch


def cross(logits,target):return -(target*logits.log_softmax(-1)).sum(-1).mean()


def loss(pred,batch,lesson):
    val,wire,order,_=pred
    x,bits,c,q,target,prices=batch
    best=c.amin(-1,keepdim=True)
    measured=q<99.
    ref=c.argmin(-1)
    z=val-val.mean(-1,keepdim=True)
    error=(val-c)
    center=F.smooth_l1_loss(z,c-c.mean(-1,keepdim=True))
    absolute=F.smooth_l1_loss(error,torch.zeros_like(error))
    full=wire.masked_fill(~measured,-1.e4)
    if lesson=='imitate':
        objective=F.cross_entropy(-val,ref)
        objective=objective+F.cross_entropy(wire.flatten(0,1),q.argmin(2).flatten())
    else:
        objective=.5*absolute+1.4*center+cross(-z/.55,(-c/.55).softmax(-1))
        objective=objective+.7*cross(full,(q/-.5).masked_fill(~measured,-1.e4).softmax(-1))
        # The structural projection labels other feasible wirings, even
        # when an expensive implementation wasn't built.
        coarse=(-prices*.33).masked_fill(prices==255,-1.e4)
        objective=objective+.55*cross(wire[:,:,:-1],coarse.softmax(-1))
        objective=objective+.25*cross(wire,(-q/.5).masked_fill(~measured,-1.e4).softmax(-1))
    objective=objective+.1*cross(order,target)
    pick=val.argmin(1)
    base=c[:,0]-best.flatten()
    regret=c.gather(1,pick[:,None])-best
    w=wire[:,:,:-1].argmax(-1,keepdim=True)
    match=prices.gather(2,w).squeeze(-1)
    legal=match<255
    count=Counter(n=len(c),loss=float(objective.detach())*len(c),options=c.numel(),
        sign=float(regret.sum()),source=float(base.sum()),
        correct=int((regret<.00001).sum()),possible=int(legal.sum()),
        wire=int((match==prices.amin(-1)).sum()))
    return objective,count


def epoch(net,opt,rows,a,j):
    terms=Counter()
    net.train(opt is not None)
    t=cpu()
    with torch.set_grad_enabled(opt is not None):
        for batch in groups(rows,a,j,opt is not None):
            if opt is not None:opt.zero_grad(set_to_none=True)
            y=net(batch[0],batch[1])
            objective,counts=loss(y,batch,a.lesson)
            if opt is not None:
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            terms.update(counts)
    return dict(terms,cpu=cpu()-t)


def summary(t):
    return [round(t['loss']/t['n'],4),round(t['sign'],3),round(t['source'],3),
             t['correct'],t['n'],t['wire'],t['possible'],t['options']]


def fit(a):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    start=cpu()
    t=time.monotonic()
    x,v,tag=fetch(a)
    net=Generator(a.width,a.depth,a.rank)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01)
    cfg=dict(engine=code(),parents=tag,**{k:v for k,v in vars(a).items()
                              if k not in ('book','data','out','stop')})
    a.out.mkdir(exist_ok=True,parents=True)
    state=a.out/'resume.pt'
    log=[]
    first=a.out/'initial.safetensors'
    if state.exists():
        record=torch.load(state,map_location='cpu',weights_only=True)
        require(record['cfg']==cfg,'checkpoint mismatch')
        net.load_state_dict(record['net'])
        opt.load_state_dict(record['optimizer'])
        torch.random.set_rng_state(record['rng'])
        log=record['log']
    else:publish(net,first,dict(cfg=cfg,epoch=-1))
    size=sum(p.numel() for p in net.parameters())
    print('fit',tag,size,len(x),len(v),a.lesson,len(log),flush=True)
    for j in range(len(log),a.epochs):
        for g in opt.param_groups:g['lr']=a.lr*(.1+.9*math.cos(math.pi*.5*j/a.epochs)**2)
        train=epoch(net,opt,x,a,j)
        dev=epoch(net,None,v,a,j)
        log.append(dict(epoch=j,train=train,validation=dev))
        print(j,summary(train),summary(dev),round(train['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=state.with_suffix('.partial')
        torch.save(dict(cfg=cfg,log=log,net=net.state_dict(),optimizer=opt.state_dict(),
                        rng=torch.random.get_rng_state()),tmp)
        tmp.replace(state)
        if a.stop and j+1==a.stop:return
    for kind in ('last','int8'):publish(net,a.out/(kind+'.safetensors'),
                                      dict(cfg=cfg,epoch=a.epochs-1),kind=='int8')
    checks={}
    for name in ('initial','last','int8'):
        path=a.out/(name+'.safetensors')
        loaded,meta=restore(path)
        require(meta['meta']['cfg']==cfg,'wrong checkpoint')
        results=epoch(loaded,None,v,a,a.epochs)
        checks[name]=dict(metrics=results,sha=sha(path.read_bytes()))
    write(a.out/'scores.json',dict(cfg=cfg,log=log,checks=checks,parameters=size,
              cpu=cpu()-start,wall=time.monotonic()-t,peak_kib=resource.getrusage(0).ru_maxrss))
    print('checks',{k:summary(z['metrics']) for k,z in checks.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--lesson',choices=['value','imitate','shuffled'],default='value')
    for k,v in dict(train=384,valid=64,width=48,depth=2,rank=8,batch=24,epochs=16,
                   lr=.0025,seed=773,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
