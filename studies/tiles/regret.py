"""Counterfactual training of a local neural implementation model.

Fit a soft distribution over implementations of one function. A small
temperature concentrates capacity near the feasible area frontier. A
second, higher temperature measures the cost of choosing a substantially
worse circuit. Mapped and routed effects are separate observables.
"""
from learn_cost import (torch,nn,F,math,time,cpu,json,random,Counter,Path,resource,
                  require,sha,raw,argparse,write,corpus,batch,group,huber,describe,
                  report,defaultdict,code as data)
from charges import Charges,export,restore


def code():return sha(Path(__file__).read_bytes()+data().encode())


def centered(x,ids,n):
    return x-group(x,ids,n)/group(torch.ones_like(x),ids,n)


def normalization(logits,ids,n):
    terms=logits.clamp(-65.,65.)
    return terms-group(terms.exp(),ids,n).log()


def contrast(loc,truth,ids,n,objective):
    p=loc.log()
    y=truth.log()
    delta=p-y
    residual=centered(delta,ids,n)
    counts=group(torch.ones_like(delta),ids,n)
    scale=p.new_tensor([1.75,.38])
    direct=(scale*huber(delta)/counts).sum()/n
    if objective=='absolute':return direct
    paired=(scale*huber(residual)/counts).sum()/n
    if objective=='error':return paired+.2*direct
    result=.07*direct+.35*paired
    if objective=='no-pair':return direct
    deadline=math.log(2.)
    # The ordinary area metric excludes misses. A smooth barrier is used
    # during training only. This penalty is not an acceptance criterion.
    for temp,penalty in ((.034,0.),(.085,1.35)):
        def log_dist(z):
            cost=z[:,:1]+penalty*torch.relu(z[:,1:2]-deadline)
            return normalization(-centered(cost,ids,n)/temp,ids,n)
        estimated=log_dist(p)
        actual=log_dist(y)
        kl=(actual.exp()*(actual-estimated)).sum()/n
        result=result+temp*kl
    return result


def risk(out,y,sizes,a):
    ids=torch.repeat_interleave(torch.arange(len(sizes)),sizes)
    score=contrast(out[:,:2],y[:,:2],ids,len(sizes),a.method)
    active=y[:,2]>0
    if not active.any() or a.method=='mapping':return score
    # Independent calibration of physical correction. Predicted mapped
    # costs are detached in the forward pass. Never train on the ratio
    # of a routed measurement and a guessed pre-route measurement.
    ratio=out[active,2:]/out[active,:2].detach()
    observed=y[active,2:]/y[active,:2]
    g=ids[active]
    n=len(torch.unique(g))
    r=ratio.log()-observed.log()
    diff=centered(r,g,len(sizes))
    weight=r.new_tensor([1.,.25])
    return score+(weight*(huber(r)+huber(diff))/group(torch.ones_like(r),g,len(sizes))).sum()/n


def evaluate(net,rows,a):
    net.eval()
    stats=defaultdict(Counter)
    with torch.no_grad():
        for j in range(0,len(rows),a.batch):
            pack=rows[j:j+a.batch]
            x,s,h,_,_=batch(pack,'paired',0)
            v=net(x,s,h)
            require(torch.isfinite(v).all().item(),'nonfinite')
            report(pack,v,stats)
    return dict(stats={k:dict(v) for k,v in stats.items()})


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tick=cpu()
    wall=time.monotonic()
    data_,hold,signature=corpus(a)
    require(data_ and hold and not ({r[-2] for r in data_}&{r[-2] for r in hold}),'partition')
    cfg=dict(train=signature,code=code(),**{k:v for k,v in vars(a).items() if k not in ('out','from_db','stop')})
    net=Charges(a.width,a.depth,a.method!='local')
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    a.out.mkdir(exist_ok=True,parents=True)
    ck=a.out/'resume.pt'
    history=[]
    if ck.exists():
        state=torch.load(ck,weights_only=True,map_location='cpu')
        require(state['config']==cfg,'inconsistent restart')
        history=state['history']
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        torch.random.set_rng_state(state['rng'])
    else:export(net,a.out/'initial.safetensors',cfg)
    totals=dict(parents=len({x[-2] for x in data_}),training=len(data_),validation=len(hold),
            graphs=sum(len(x[1]) for x in data_),gates=sum(len(x[0]) for x in data_),
            params=sum(v.numel() for v in net.parameters()))
    print('start',a.method,totals,signature,len(history),flush=True)
    for i in range(len(history),a.epochs):
        t=cpu()
        order=list(data_)
        random.Random(a.seed+100*i).shuffle(order)
        net.train()
        for g in opt.param_groups:g['lr']=a.lr*(.08+.92*math.cos(math.pi*.5*i/a.epochs)**2)
        total=0
        for j in range(0,len(order),a.batch):
            pack=order[j:j+a.batch]
            x,s,h,counts,y=batch(pack,a.method,a.seed)
            opt.zero_grad(set_to_none=True)
            v=net(x,s,h)
            f=risk(v,y,counts,a)
            f.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
            opt.step()
            total+=f.item()*len(pack)
        val=evaluate(net,hold,a)
        history.append(dict(epoch=i,loss=total/len(order),score=val,cpu=cpu()-t))
        print(i,round(total/len(order),5),describe(val),round(cpu()-t,2),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=ck.with_suffix('.part')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),config=cfg,history=history,
                rng=torch.random.get_rng_state()),tmp)
        tmp.replace(ck)
        if i+1==a.stop:return
    for name in ('last','int8'):export(net,a.out/(name+'.safetensors'),cfg,name=='int8')
    tests={}
    for name in ('initial','last','int8'):
        path=a.out/(name+'.safetensors')
        model,record=restore(path)
        require(record['meta']==cfg,'export')
        check=evaluate(model,hold,a)
        tests[name]=dict(sha=sha(path.read_bytes()),test=check)
        print(name,describe(check),flush=True)
    write(a.out/'results.json',dict(config=cfg,counts=totals,history=history,checks=tests,
               cpu=cpu()-tick,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--from-db',action='append',required=True)
    p.add_argument('--method',choices=('regret','absolute','error','mapping','local','shuffle'),default='regret')
    for k,v in dict(width=32,depth=2,batch=16,epochs=28,lr=.003,seed=1331,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
