"""Fit from the errors and missed opportunities of an earlier closed policy.

Separate predictions of stopping now and benefit from continuing.
A leaf the policy never expanded is censored, not a demonstration
that further work is useless. We only supervise continuation at
expanded states and at the actual planning horizon. Multiple paths
ending at the same suffix are not independent training parents.
"""
from outlook import (Power,Lesson,label,examples,torch,F,nn,Path,cpu,time,require,math,
           np,random,Counter,load,fetch,base64,db_open,sha,raw,json,resource,argparse,
           save,recover,write)
from fit_value import (compare,pack,diagnostics,result,code as fit)
from cycle import code as acquire


def code():return sha(Path(__file__).read_bytes()+(fit()+acquire()).encode())


def observations(a):
    b=load(a.book)
    db=db_open(a.cycles)
    cfg=json.loads(db.execute('select config from header where idx=0').fetchone()[0])
    require(cfg['book']==sha(raw(b)) and cfg['engine']==acquire(),'acquisition version')
    require(cfg['depth']==4,'depth')
    items=[[],[]]
    ids=[]
    stats=Counter()
    if a.mix:
        t,h,d,cache=examples(a)
        ids.append(d)
        items=[[(v,torch.ones(len(v.inputs),dtype=torch.bool)) for v in group] for group in (t,h)]
        stats.update(cache)
    for i,r in enumerate(b['parts']['train'][:a.closed]):
        h=r['digest']
        v=fetch(db,(h,'train',i))
        require(v and v['seal']==sha(raw(v['data'])) and v['data']['parent']==h,
                'missing earlier policy '+str(i))
        z=v['data']
        bits=base64.b64decode(v['features'],validate=True)
        require(sha(bits)==z['features'],'features')
        x=np.frombuffer(bits,'<f2').reshape(-1,475)
        y,mask=label(z,None)
        paths=[tuple(t['gates']) for t in z['paths']]
        expanded={s[:-1] for s in paths if s}
        observed=np.array([s in expanded or len(s)==4 for s in paths],bool)
        require(len(paths)==len(x) and np.isfinite(x).all(),'shape')
        hold=int(h[:10],16)%11==0
        ids.append((h,v['seal'],hold))
        if a.method=='shuffled' and not hold:
            rng=random.Random(str(a.seed)+h)
            order=list(range(len(x)))
            rng.shuffle(order)
            y,observed=y[order],observed[order]
        if not hold:stats.update(closed=1,states=len(paths),observed=int(observed.sum()))
        row=Lesson(torch.from_numpy(x.astype(np.float32)),torch.from_numpy(y),torch.from_numpy(mask),h)
        items[hold].append((row,torch.from_numpy(observed)))
    valid=set(v.name for v,_ in items[1])
    train=set(v.name for v,_ in items[0])
    require(valid and train and not valid&train,'parent leakage')
    stats.update(fit_parents=len(train),held_parents=len(valid))
    return *items,sha(raw([cfg,ids])),dict(stats)


def loss(net,pairs,a):
    x,y,v,s=pack([u for u,k in pairs])
    observed=torch.zeros_like(v)
    for i,(_,m) in enumerate(pairs):observed[i,:len(m)]=m
    if a.uncensored:observed=v
    q=net(x.flatten(0,1)).view(*v.shape,4)
    value=compare(q[:,:,:1],y[:,:,:1],v).mean()
    outcome=y[:,:,:1] if a.method=='immediate' else y[:,:,1:2]
    future=compare(q[:,:,1:2],outcome,observed)
    # The future value is upper bounded by stopping. Supervise the
    # magnitude of the option in addition to its relative ordering.
    predicted=q[:,:,0]-q[:,:,1]
    truth=16.*(y[:,:,0]/outcome[:,:,0].clamp_min(1.)).clamp_min(.001).log()
    effect=F.smooth_l1_loss(predicted[observed],truth[observed],beta=.5)
    score=value+.65*future.mean()+.35*effect
    if a.method=='joint' and s.any():
        label_loss=compare(q[:,:,2:],y[:,:,2:],s)
        k=s.sum(1)>=2
        if k.any():score=score+.6*(label_loss[k,0]+.2*label_loss[k,1]).mean()
    return score,(q.detach(),y,v,s,x[:,:,11]),observed


def epoch(net,opt,rows,a,j):
    t=cpu()
    indices=list(rows)
    if opt:random.Random(997*a.seed+j).shuffle(indices)
    # Group like shapes to avoid wasting memory on padding.
    indices.sort(key=lambda r:len(r[1])>30)
    stats={k:Counter() for k in ('proxy','future','mapped','delay')}
    target=0.
    net.train(opt is not None)
    with torch.set_grad_enabled(opt is not None):
        for i in range(0,len(rows),a.batch):
            block=indices[i:i+a.batch]
            if opt:opt.zero_grad(set_to_none=True)
            objective,extras,mask=loss(net,block,a)
            require(torch.isfinite(objective).item(),'loss not finite')
            if opt:
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
            else:
                # The earlier 25-state records contain terminal closure
                # labels for every retained act. On-policy leaves may be
                # censored in the deferred and immediate diagnostics.
                q,y,_,s,prices=extras
                diagnostics((q,y,mask,s,prices),stats)
            target+=objective.item()*len(block)
    return dict(loss=target/len(rows),cpu=cpu()-t,stats={k:dict(v) for k,v in stats.items()})



def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    wall=time.monotonic()
    rows,hold,digest,stats=observations(a)
    info=dict(engine=code(),inputs=digest,**{k:v for k,v in vars(a).items() if k not in
                    ('book','traces','feedback','signals','cycles','out','stop')})
    model=Power(a.width,a.repeats,a.kind)
    stats.update(parameters=sum(w.numel() for w in model.parameters()),validation=len(hold))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.017)
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/'resume.pt'
    record=[]
    if path.exists():
        q=torch.load(path,map_location='cpu',weights_only=True)
        require(q['stamp']==info,'run changed')
        model.load_state_dict(q['model'])
        opt.load_state_dict(q['optimizer'])
        torch.set_rng_state(q['rng'])
        record=q['record']
    else:save(model,a.out/'initial.safetensors',info)
    print(a.kind,a.method,stats,digest,len(record),flush=True)
    for j in range(len(record),a.epochs):
        for group in opt.param_groups:group['lr']=a.lr*(.08+.92*math.cos(.5*math.pi*j/a.epochs)**2)
        tr=epoch(model,opt,rows,a,j)
        dev=epoch(model,None,hold,a,j)
        record.append(dict(epoch=j,train=tr,validation=dev))
        print(j,round(tr['loss'],3),result(dev),round(tr['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=path.with_suffix('.partial')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                      record=record,stamp=info),tmp)
        tmp.replace(path)
        if j+1==a.stop:return
    for k in ('last','int8'):save(model,a.out/(k+'.safetensors'),info,k=='int8')
    test={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        net,stamp=recover(f)
        require(stamp['meta']==info,'export')
        measured=epoch(net,None,hold,a,a.epochs)
        print(k,result(measured),flush=True)
        test[k]=dict(sha=sha(f.read_bytes()),results=measured)
    write(a.out/'metrics.json',dict(config=info,stats=stats,log=record,check=test,
             cpu=cpu()-t,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','traces','signals','feedback','cycles','out'):p.add_argument(key,type=Path)
    p.add_argument('--kind',choices=('full','unpriced','template','local'),default='full')
    p.add_argument('--method',choices=('joint','immediate','shuffled','no-feedback','proxy'),default='joint')
    for k,v in dict(epochs=24,seed=4883,lr=.002,width=64,repeats=2,batch=32,end=1024,
                   measured=128,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--closed',type=int,default=512)
    p.add_argument('--mix',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--uncensored',action='store_true')
    a=p.parse_args()
    require(a.mix or a.method!='joint','no hardware labels')
    train(a)

