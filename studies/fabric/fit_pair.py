"""Distill ordered programs. Explicit interventions isolate interaction and order."""
from coupled import (Task,Relation,N,Policy,nn,torch,np,require,
            Counter,sha,raw,Path,batch,Analyzer,F,save,restore,cpu,time,resource,math,
            argparse,json,code as architecture)
from atlas_pairs import (db_open,cases,recover,style,library,zlib,base64,random,position,path,
                          code as data_version)
from mesh import fetch


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


def dataset(parents,source,first,last,lib):
    db=db_open(source)
    meta=json.loads(db.execute('select config from header').fetchone()[0])
    kind=meta['source']
    book=cases(parents,kind)
    require(meta['engine']==data_version() and meta['book']==sha(raw(book)),'data fingerprint')
    train,dev=[],[]
    signatures=[]
    for i in range(first,last):
        row=book['parts']['train'][i]
        q=fetch(db,(row['digest'],'train',i))
        require(q and q['parent']==row['digest'] and style(row,kind)==q['style'],'missing row '+str(i))
        body=base64.b64decode(q['cost'],validate=True)
        require(sha(body)==q['seal'] and len(body)==1+N+N*N,'corrupt matrix')
        task=Task(Relation(recover(row,kind),q['style']),lib)
        obs=Analyzer(task,row['width']).observe(())
        values=np.frombuffer(body,np.uint8)
        valid=values[1:N+1]<255
        require(np.array_equal(valid,obs.valid[:-1]),'single-gate legality')
        require(not (values[1+N:].reshape(N,N)[~valid]<255).any(),'repaired impossibility')
        # Check a deterministic sample of absolute prices and their
        # *swapped* counterparts directly against the solver.
        rng=random.Random('matrix.1/'+row['digest'])
        keys=[(),path(int(values.argmin()))]+[(rng.randrange(N),) for _ in range(3)]
        for k in range(5):
            p=path(N+1+rng.randrange(N*N))
            keys.extend((p,p[::-1]))
        v,_=task.run(keys)
        require([int(values[position(k)]) for k in keys]==[min(255,int(x) if x>=0 else 255)
                                                    for x in v[:,0]],'mismatched search')
        split=int(row['digest'][:10],16)%7==0
        (dev if split else train).append((obs,values))
        signatures.append((row['digest'],q['seal'],split))
    db.close()
    return train,dev,sha(raw([meta,signatures]))


def targets(observations):
    records,bills=zip(*observations)
    x=batch(records)
    y=torch.from_numpy(np.stack(bills)).float()
    z=y[:,0]
    single=y[:,1:1+N]
    grid=y[:,1+N:].view(-1,N,N)
    return x,z,single,grid


def objective(model,t,a):
    x,base,single,y=t
    valid=y<255
    v=single<255
    cost,ok,head=model(*x)
    penalty=F.binary_cross_entropy_with_logits(ok,valid.float())
    effective=cost-.65*F.logsigmoid(ok)
    target=(y-base[:,None,None])/3.
    single_target=(single-base[:,None])/3.
    fit=F.smooth_l1_loss(cost[valid],target[valid],beta=.5)
    above=F.smooth_l1_loss(head[v],single_target[v],beta=.5)
    # The joint loss uses all pairs, including successful completions
    # whose first action is expensive.
    if a.loss=='single':return above
    output=effective.masked_fill(~v[:,:,None],1.e4)
    kw=2.5
    score=-kw*output.flatten(1)
    probs=(-kw*target.flatten(1)).softmax(1)
    rank=-(probs*score.log_softmax(1)).sum(1).mean()
    if a.loss=='estimate':return fit+penalty+.5*above
    axis=target-target.transpose(1,2)
    pairs=valid&valid.transpose(1,2)&(axis!=0)
    if pairs.any():
        oriented=F.smooth_l1_loss((cost-cost.transpose(1,2))[pairs],axis[pairs],beta=.4)
    else:oriented=cost.new_zeros(())
    return penalty+.35*fit+.25*above+rank+.4*oriented


@torch.inference_mode()
def measure(model,t,total,keep):
    x,base,single,y=t
    v=single<255
    cost,step=model.scores(x)
    total.update(n=len(base))
    flat=y.flatten(1)
    floor=flat.amin(1)
    for name,q in [('neural',cost),('separate',step[:,:,None]+step[:,None,:]),
            ('immediate',single[:,:,None]+single[:,None,:])]:
        # Immediate is an additional teacher-aided probe and pays
        # *all* first-step solver calls. The learned policy sees none.
        q=q.masked_fill(~v[:,:,None],1.e4)
        ids=q.flatten(1).topk(keep,largest=False).indices
        pick=flat.gather(1,ids)
        top=pick[:,0]
        best=pick.amin(1)
        no_op=torch.minimum(base,best)
        initial=single.gather(1,ids//N)
        later=single.gather(1,ids%N)
        missed=(initial>base[:,None])&(later>base[:,None])&(later<255)
        won=missed&(pick<base[:,None])
        fields=dict(top=(top==floor),hit=(best==floor),invalid=(top==255),
            gain=(base-no_op),possible=(base-torch.minimum(base,floor)),
            stuck=won.any(1),win=(best<base),better=(best<single.amin(1)))
        for k,z in fields.items():total[name+'.'+k]+=int(z.sum())



def epoch(model,opt,rows,a,i):
    t=cpu()
    model.train(opt is not None)
    result=Counter()
    groups=rows.copy()
    if opt:random.Random(a.seed*811+i).shuffle(groups)
    loss=0.
    with torch.set_grad_enabled(opt is not None):
        for j in range(0,len(groups),a.batch):
            q=groups[j:j+a.batch]
            x=targets(q)
            y=objective(model,x,a)
            require(bool(torch.isfinite(y)),'infinite loss')
            loss+=y.item()*len(q)
            if opt:
                opt.zero_grad(set_to_none=True)
                y.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            else:measure(model,x,result,a.keep)
    return dict(stats=dict(result),loss=loss/len(groups),cpu=cpu()-t)


def summary(d):
    s=d['stats']
    return [round(d['loss'],4)]+[s[k+'.'+j] for k in ('neural','separate','immediate')
          for j in ('top','hit','gain','stuck','invalid')]+[s['neural.possible']]


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    w=time.monotonic()
    lib=library()
    train,dev,sig=dataset(a.parents,a.source,a.start,a.end,lib)
    require(train and dev,'split')
    opts={k:v for k,v in vars(a).items() if k not in ('parents','source','out','stop')}
    model=Policy(a.width,a.layers,a.rank,a.mode)
    parameters=sum(p.numel() for p in model.parameters())
    cfg=dict(source=sig,version=code(),train=len(train),valid=len(dev),number=parameters,**opts)
    print(sha(raw(cfg)),len(train),len(dev),parameters,round(cpu()-t,2),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    resume=a.out/'resume.pt'
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.015)
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=True)
        require(cfg==r['cfg'],'resume settings')
        model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer'])
        torch.random.set_rng_state(r['rng'])
        history=r['history']
    else:
        save(model,a.out/'initial.safetensors',cfg)
        history=[]
    for i in range(len(history),a.epochs):
        opt.param_groups[0]['lr']=a.lr*(.65+.35*math.cos(i*math.pi/a.epochs))
        steps=epoch(model,opt,train,a,i)
        value=epoch(model,None,dev,a,i)
        history.append(dict(epoch=i,train=steps,valid=value))
        print(i,round(steps['loss'],4),summary(value),round(steps['cpu'],3),flush=True)
        tmp=resume.with_suffix('.partial')
        torch.save(dict(history=history,model=model.state_dict(),optimizer=opt.state_dict(),cfg=cfg,
            rng=torch.random.get_rng_state()),tmp)
        tmp.replace(resume)
        if a.stop==i+1:return
    checks={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        if k!='initial':save(model,f,cfg,k=='int8')
        net,meta=restore(f)
        require(meta['meta']==cfg,'identity')
        v=epoch(net,None,dev,a,a.epochs)
        checks[k]=dict(sha=sha(f.read_bytes()),valid=v)
        print(k,summary(v),flush=True)
    report=dict(cfg=cfg,history=history,checks=checks,last_cpu=cpu()-t,last_wall=time.monotonic()-w,
         peak_kib=resource.getrusage(0).ru_maxrss)
    (a.out/'metrics.json').write_bytes(raw(report)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','source','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['coupled','blind','marginal','additive','symmetric'],default='coupled')
    p.add_argument('--loss',choices=['joint','estimate','single'],default='joint')
    for k,v in dict(start=0,end=128,seed=918,batch=10,width=64,rank=32,layers=2,epochs=36,
                    lr=.003,keep=16,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
