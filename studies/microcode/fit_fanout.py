"""Supervise cell probabilities, measured endpoint differences and missing mass.

The fold is assigned once per parent. Width variants, alternative programs
and individual gates do not cross that boundary. Compare static pin loading,
receiver-aware electrical propagation and a class-frequency-only network.
"""
from fanout import (load_samples,Resizer,estimate,total,pack,technology,Circuit,code as architecture,
        torch,nn,F,Counter,raw,sha,require,Path,cpu,time,random,resource,argparse,json,LIB,
        store,read,quantized,dynamic,replace,write,np)


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


def save(net,f,plan,q8=False):
    state={k:v.detach().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,t in net.named_modules():
            if isinstance(t,nn.Linear):
                state[k+'.int8'],state[k+'.scale']=quantized(state.pop(k+'.weight'))
    return store(f,state,dict(cfg=net.cfg,kind='fanout',version=architecture(),lib=LIB,
                     meta=plan,precision='int8' if q8 else 'float32'))


def restore(f):
    meta,state=read(f)
    require(meta['kind']=='fanout' and meta['version']==architecture() and meta['lib']==LIB,'incompatible model')
    cfg=meta['cfg']
    require(1<=cfg['rounds']<=12 and 8<=cfg['width']<=512 and
            cfg['view'] in ('dynamic','static','type','local'),'wrong settings')
    net=Resizer(**cfg)
    mods={}
    if meta['precision']=='int8':
        for name,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                w=state.pop(name+'.int8')
                scale=state.pop(name+'.scale')
                mods[name]=dynamic(w,scale,state.get(name+'.bias'))
                state[name+'.weight']=w.float()*scale[:,None]
    else:require(meta['precision']=='float32','wrong weights')
    net.load_state_dict(state)
    for k,v in mods.items():replace(net,k,v)
    return net.eval(),meta


def features(batch):
    circuits=[]
    owners=[]
    for j,(_,_,group) in enumerate(batch):
        for k,g in group:
            circuits.append(g)
            owners.append(j)
    return *pack(circuits),torch.tensor(owners)


def unitloss(delta,beta=1.):
    return F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=beta)


def observe(net,batch,kind):
    g,ids,lengths,owners=features(batch)
    final,est,extra,history=net(g,ids)
    n=len(batch)
    sizes=torch.bincount(owners,minlength=n)
    def relative(x):return x-(total(x,owners,n)/sizes)[owners]
    truth,placed,missing=g.answer.T
    old=g.area.gather(1,g.initial[:,None]).flatten()
    padded=total(old,ids,len(est))
    ce=F.cross_entropy(history[-1],g.labels,ignore_index=-1)
    if kind=='cells':loss=ce
    else:
        # Normalize by sqrt(cell count), not raw area. Preserve the
        # mean error on each program *and* differences between siblings.
        z=lengths.sqrt().clamp_min(1)
        target=unitloss((final-placed)/z)+.35*unitloss((est-truth)/z)
        net_error=unitloss(relative(final-placed)/z,.35)
        stray=unitloss((extra-missing)/z,.3)
        loss=target+.6*net_error+.4*stray
        if kind=='joint':loss=loss+.45*ce
    answer=history[-1].argmax(-1)
    return loss,(g,answer,est,final,padded,owners)


def score(result,batch,meter):
    g,labels,est,final,padded,parents=result
    truth,placed,missing=g.answer.T
    known=g.labels>=0
    change=known&(g.labels!=g.initial)
    meter.update(cells=int(known.sum()),changed=int(change.sum()),
                 hits=int(((labels==g.labels)&known).sum()),
                 resized_hits=int(((labels==g.labels)&change).sum()),
                 forecasts=len(est),parents=len(batch),
                 relative=float(((final-placed).abs()/placed).sum()),
                 error=float((est-truth).abs().sum()))
    for j,(_,_,options) in enumerate(batch):
        t=parents==j
        y=placed[t]
        if len(y)<2:continue
        meter['multi']+=1
        l,r=torch.triu_indices(len(y),len(y),offset=1)
        gap=y[l]-y[r]
        meter.update(pairs=int((gap!=0).sum()),spread=float(y.max()-y.min()))
        for name,v in [('pred',final[t]),('plain',padded[t])]:
            step=v[l]-v[r]
            meter[name+'_correct']+=int((step*gap>0).sum())
            meter[name+'_regret']+=float(y[v.argmin()]/y.min()-1)
            meter[name+'_optimal']+=int(y[v.argmin()]==y.min())
        meter['win']+=int(y[final[t].argmin()]<y[padded[t].argmin()])
        meter['loss']+=int(y[final[t].argmin()]>y[padded[t].argmin()])


def epoch(model,opt,rows,a,j):
    t=cpu()
    model.train(opt is not None)
    pool=list(rows)
    if opt:random.Random(a.seed*991+j).shuffle(pool)
    meters=Counter()
    value=0.
    with torch.set_grad_enabled(opt is not None):
        for offset in range(0,len(pool),a.batch):
            batch=pool[offset:offset+a.batch]
            loss,result=observe(model,batch,a.method)
            require(bool(torch.isfinite(loss)),'loss')
            value+=len(batch)*loss.item()
            if opt:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
                opt.step()
            else:score(result,batch,meters)
    return dict(loss=value/len(pool),stats=dict(meters),cpu=cpu()-t)


def values(q):
    z=Counter(q['stats'])
    def div(a,b):return 100*z[a]/max(1,z[b])
    return [round(x,4) for x in (q['loss'],div('hits','cells'),div('resized_hits','changed'),
        div('relative','forecasts'),div('pred_correct','pairs'),div('plain_correct','pairs'),
        div('pred_regret','multi'),div('plain_regret','multi'),z['win'],z['loss'])]


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t=cpu()
    w=time.monotonic()
    opts={k:v for k,v in vars(a).items() if k not in ('out','parents','source','stop')}
    rows,status,tag=load_samples(a.parents,a.source,a.start,a.end)
    train=[r for r in rows if int(r[1][:8],16)%5!=0]
    val=[r for r in rows if int(r[1][:8],16)%5==0]
    require(train and val,'incomplete folds')
    net=Resizer(a.width,a.rounds,a.view)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.012)
    cfg=dict(engine=code(),parents=tag,train=len(train),valid=len(val),**opts)
    print(sha(raw(cfg)),len(train),len(val),status,sum(x.numel() for x in net.parameters()),flush=True)
    resume=a.out/'resume.pt'
    a.out.mkdir(parents=True,exist_ok=True)
    history=[]
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        require(saved['cfg']==cfg,'wrong experiment')
        net.load_state_dict(saved['network'])
        opt.load_state_dict(saved['optimizer'])
        history=saved['history']
        torch.random.set_rng_state(saved['rng'])
    else:save(net,a.out/'initial.safetensors',cfg)
    for j in range(len(history),a.epochs):
        s=epoch(net,opt,train,a,j)
        v=epoch(net,None,val,a,j)
        print(j,round(s['loss'],4),values(v),round(s['cpu'],4),flush=True)
        history.append(dict(step=j,train=s,valid=v))
        tmp=resume.with_suffix('.partial')
        torch.save(dict(cfg=cfg,network=net.state_dict(),optimizer=opt.state_dict(),
                        history=history,rng=torch.random.get_rng_state()),tmp)
        tmp.replace(resume)
        if j+1==a.stop:return
    checks={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        if k!='initial':save(net,f,cfg,k=='int8')
        test,meta=restore(f)
        require(cfg==meta['meta'],'different checkpoint')
        v=epoch(test,None,val,a,a.epochs)
        checks[k]=dict(sha=sha(f.read_bytes()),validation=v)
        print(k,values(v))
    write(a.out/'metrics.json',dict(cfg=cfg,data=status,epochs=history,checks=checks,cpu=cpu()-t,
                  wall=time.monotonic()-w,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','source','out'):p.add_argument(k,type=Path)
    p.add_argument('--view',choices=['dynamic','type','local','static'],default='dynamic')
    p.add_argument('--method',choices=['joint','total','cells'],default='joint')
    for k,v in dict(seed=625,rounds=4,batch=5,width=48,epochs=40,lr=.003,start=1024,end=1088,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
