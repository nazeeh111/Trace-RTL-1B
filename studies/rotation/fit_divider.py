"""Fit the switch allocator and test immediate, deferred and shuffled teaching."""
from divider import (Writer,torch,F,nn,raw,sha,Path,Counter,cpu,time,require,random,
            dataset,math,resource,json,argparse,restore,save,write,code as writer)


def code():return sha(Path(__file__).read_bytes()+writer().encode())


def loss(p,y):
    # Mask-independent relative price of each alternative for one parent.
    p=p-p.mean(1,keepdim=True)
    y=y-y.mean(1,keepdim=True)
    return F.smooth_l1_loss(p,y,beta=.45)+.35*F.kl_div(
             (-p/.5).log_softmax(1),(-y/.5).softmax(1),reduction='batchmean')


def compare(obs,tags,mask):
    count=mask.sum(1,keepdim=True).clamp_min(1)
    def center(q):return q-(q*mask).sum(1,keepdim=True)/count
    return F.smooth_l1_loss(center(obs)[mask],center(tags)[mask],beta=.7)


def outputs(net,x,y,m,z,method):
    b,n=y.shape
    k=n.bit_length()-1
    vals,h=net(x.flatten(0,1))
    now,mapped,delay=vals.reshape(b,n,3).unbind(2)
    h=h.reshape(b,n,-1)
    q=y.log()*20.
    total=loss(now,q)
    choices=[]
    if method=='joint' and int(m.sum())>0:
        labels=z.clamp_min(.001).log()*20.
        total=total+.6*(compare(mapped,labels[:,:,0],m)+.15*compare(delay,labels[:,:,1],m))
    for j in range(1,k+1):
        count=1<<j
        # A low j-bit choice denotes every extension with those same
        # digits. Evaluate both children at each possible prefix.
        truth=q.reshape(b,-1,count).amin(1)
        immediate=now[:,:count].reshape(-1,1)
        future=net.future(h[:,:count].reshape(-1,h.shape[-1]),immediate,k,j).view(b,count)
        children=future.reshape(b,2,-1)
        choices.append(children.detach())
        t=truth if method!='immediate' else q[:,:count]
        if method=='imitate':
            # Only supervise the branch at the oracle's current state.
            path=y.argmin(1)
            here=path%int(count/2)
            logits=-children[torch.arange(b),:,here]
            term=F.cross_entropy(logits,(path>>(j-1))&1)
        else:
            # Regret is relative to the available pair at each node.
            option=(q[:,:count]-t).clamp_min(0)
            saving=now[:,:count]-future
            term=loss(children.transpose(1,2).reshape(-1,2),t.view(b,2,-1).transpose(1,2).reshape(-1,2))
            term=term+.25*F.smooth_l1_loss(saving,option,beta=.45)
        total=total+term/k
    return total,choices,now.detach(),mapped.detach()


def metrics(y,choices,now,mapped,c):
    n,k=y.shape[1],y.shape[1].bit_length()-1
    idx=torch.arange(len(y))
    seed=torch.zeros(len(y),dtype=torch.long)
    greedy=seed
    active=seed
    immediate=seed
    for j,child in enumerate(choices):
        step=1<<j
        active=active+step*child[idx,:,active].argmin(1)
        greedy=greedy+step*(y[idx,greedy+step]<y[idx,greedy]).long()
        immediate=immediate+step*(now[idx,immediate+step]<now[idx,immediate]).long()
    fixed=(1<<(k//2))-1
    alt=n-(1<<(k//2))
    optimum=y.min(1).values
    c.update(n=len(y),oracle=int(optimum.sum()))
    for label,selection in [('first',active),('immediate',immediate),
             ('greedy',greedy),('low',fixed),('high',alt),('input',n-1),
             ('output',0),('search',now.argmin(1)),('map',mapped.argmin(1))]:
        data=y[idx,selection]
        c[label+'.sum']+=int(data.sum())
        c[label+'.gap']+=float((100.*(data/optimum-1.)).sum())
        c[label+'.hit']+=int((data==optimum).sum())
        c[label+'.wins']+=int((data<y[idx,greedy]).sum())
        c[label+'.loss']+=int((data>y[idx,greedy]).sum())


def epoch(net,sets,opt,a,j):
    t=cpu()
    count=0
    total=0.
    stats=Counter()
    blocks=[]
    g=random.Random('teach.%s.%s'%(j,a.seed))
    for k,v in sorted(sets.items()):
        idx=list(range(len(v.x)))
        if opt:g.shuffle(idx)
        for start in range(0,len(idx),a.batch):blocks.append((k,idx[start:start+a.batch]))
    if opt:g.shuffle(blocks)
    net.train(opt is not None)
    with torch.set_grad_enabled(opt is not None):
        for k,idx in blocks:
            v=sets[k]
            if opt:opt.zero_grad(set_to_none=True)
            value,c,p,q=outputs(net,v.x[idx],v.scores[idx],v.measured[idx],v.labels[idx],a.method)
            require(torch.isfinite(value).item(),'invalid objective')
            count+=len(idx)
            total+=float(value.detach())*len(idx)
            if not opt:metrics(v.scores[idx],c,p,q,stats)
            else:
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
    return dict(cpu=cpu()-t,parents=count,loss=total/count,stats=dict(stats))


def report(r):
    t=r['stats']
    return [round(t[name+'.gap']/t['n'],3) for name in
           ('first','immediate','greedy','low','high','search')]+[
           t['first.hit'],t['first.wins'],t['first.loss']]


def train(a):
    t=cpu()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    inputs,valid,counts,token=dataset(a)
    model=Writer(a.h,a.layers,a.view)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.015)
    cfg=dict(engine=code(),token=token,parameters=sum(v.numel() for v in model.parameters()),
           **{k:v for k,v in vars(a).items() if k!='stop' and not isinstance(v,Path)})
    a.out.mkdir(parents=True,exist_ok=True)
    resume=a.out/'resume.pt'
    record=[]
    if resume.exists():
        q=torch.load(resume,map_location='cpu',weights_only=True)
        require(q['cfg']==cfg,'checkpoint configuration')
        model.load_state_dict(q['net'])
        opt.load_state_dict(q['opt'])
        torch.set_rng_state(q['rng'])
        record=q['log']
    else:save(model,a.out/'initial.safetensors',cfg,False)
    print(token,cfg['parameters'],len(record),counts,flush=True)
    for j in range(len(record),a.epochs):
        for g in opt.param_groups:g['lr']=a.lr*(.08+.92*(.5+.5*math.cos(math.pi*j/a.epochs)))
        tr=epoch(model,inputs,opt,a,j)
        vs=epoch(model,valid,None,a,j)
        record.append(dict(train=tr,valid=vs))
        print(j,round(tr['loss'],4),round(vs['loss'],4),report(vs),round(tr['cpu'],3),flush=True)
        tmp=resume.with_suffix('.part')
        torch.save(dict(cfg=cfg,log=record,net=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),tmp)
        tmp.replace(resume)
        if j+1==a.stop:return
    tests={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        if k!='initial':save(model,f,cfg,k=='int8')
        net,meta=restore(f)
        require(meta['meta']==cfg,'configuration')
        vs=epoch(net,valid,None,a,a.epochs)
        tests[k]=dict(sha=sha(f.read_bytes()),metrics=vs)
        print(k,report(vs),flush=True)
    write(a.out/'scores.json',dict(config=cfg,data=counts,log=record,check=tests,cpu=cpu()-t,
              wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','prices','signals','feedback','out'):p.add_argument(k,type=Path)
    p.add_argument('--view',choices=('full','local','position','no-phase','no-location'),default='full')
    p.add_argument('--method',choices=('future','immediate','imitate','joint','shuffled'),default='future')
    for k,v in dict(train=4096,valid=256,measured=0,h=64,layers=2,epochs=18,seed=329,batch=64,
                    lr=.002,stop=0).items():p.add_argument('--'+k,type=type(v),default=v)
    a=p.parse_args()
    require(0<=a.measured<=a.train and (a.method!='joint' or a.measured>0),'labels')
    train(a)

