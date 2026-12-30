"""Train a generator directly on differentiable circuit consequences.

Pretraining poses random interval prices and arrival surfaces independent
of any design. Optional continuation uses the learned price model on
fitting donors only. There are no sampled actions, reward estimates,
external test labels or imitation traces in either phase.
"""
from interval_actor import (torch,nn,Actor,Price,menu,metric,pack,initialize,mirror,origin,
    round_plan,Path,require,time,math,raw,json,sha,random,Counter,dataclass,save_actor,
    load_actor,load,code as generator)
from fit_spans import dataset,code as training,resource,argparse


def code():return sha(Path(__file__).read_bytes()+(training()+generator()).encode())


def simulation(h,k,g):
    def u(size):return torch.rand(k,size,dtype=torch.float64,generator=g)
    n=h.n
    i,j=h.ends.T
    d=h.x[:,7]*6
    hold=u(n+1)*u(1)*.16
    wire=.04*u(1)*(j-i)/n
    cost=u(1)*2.3+.30
    area=cost*(.75+.50*u(h.r))
    entry=.18+u(1)*.76
    charge=h.stagger((j-i>1)*((u(1)-.55)*1.35+u(len(j))*.22-.11))
    delay=h.stagger(.017+u(1)*.079+wire+u(len(j))*.009)
    local=h.stagger(entry+hold[:,j]+d*(.055+.115*u(1)))
    finish=.035+u(1)*.22+u(n+1)*.04
    # Critical endpoints include the final carry, distant reduction
    # logic and a random interior lane under a large output load.
    finish[:,-1]+=.35*u(1)[:,0]
    finish.scatter_add_(1,torch.randint(n+1,(k,1),generator=g),u(1)*.42)
    return Price(area,charge,(u(1)[:,0]*16+4)*n,delay,local,finish,u(1)[:,0]*.72)


def practice(a,net,j,teacher=None,test=False):
    seed=a.seed+60733+j if not test else 7401
    r=random.Random(seed)
    g=torch.Generator().manual_seed(seed)
    k=a.batch
    for _ in range(a.validate if test else a.updates):
        if teacher is None:
            n=r.choice((11,15,23,31))
            h=menu(n,r.randrange(4))
            prices=simulation(h,k,g)
        else:
            guide,bank=teacher
            n=r.choice(sorted(bank))
            h=menu(n,r.randrange(4))
            data=pack(r.choices(bank[n],k=k))
            prices=initialize(h,data,guide,int(r.random()<.18))
        # Price of 1 ns in equivalent cell area relative to width.
        value=torch.rand(k,dtype=torch.float64,generator=g)
        fee=(n*.12)*torch.exp(value*math.log(95.))
        yield h,prices,fee


def strategy(agent,h,prices,fee,how,steps,check=False,separate=False):
    if how in ('policy','raw'):
        require(agent.cfg['steps']==steps,'work')
        with torch.no_grad():p=agent(h,prices,fee,separate)[-1]
    elif how=='mirror':p=mirror(h,prices,fee,steps,separate)
    elif how=='neutral':p=origin(h,prices,fee).softmax(2)
    else:raise ValueError('unknown approach')
    if how=='raw':
        return torch.nn.functional.one_hot(p.argmax(2),h.n).double()
    return round_plan(h,prices,p,fee,check,separate)


def line(h,fee):
    return torch.eye(h.n,dtype=torch.float64)[None].expand(len(fee),-1,-1)


def train(a,net,opt,teacher,j):
    t=time.process_time()
    net.train()
    stats=Counter()
    for h,price,fee in practice(a,net,j,teacher):
        opt.zero_grad(set_to_none=True)
        baseline=metric(h,price,line(h,fee),fee)
        rollout=net(h,price,fee)
        increments=[]
        for step,p in enumerate(rollout,1):
            cost=metric(h,price,p,fee)
            increments.append((cost-baseline)/h.n*step)
        loss=torch.stack(increments).sum(0).mean()/(net.cfg['steps']*(net.cfg['steps']+1)/2)
        require(torch.isfinite(loss),'bad objective')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
        opt.step()
        stats.update(loss=float(loss.detach()),norm=float(norm),batch=1,examples=len(fee))
    return dict(stats,cpu=time.process_time()-t)


def assess(a,net,teacher,extra=False):
    start=time.process_time()
    net.eval()
    stats=Counter()
    for h,cost,fee in practice(a,net,0,teacher,True):
        bank={}
        # Model selection uses generated environments, or training-only
        # price predictions, never a measured external design.
        for how in (('policy','raw','mirror','neutral') if extra else ('raw','policy')):
            p=strategy(net,h,cost,fee,how,a.steps,True)
            bank[how]=metric(h,cost,p,fee)
            stats[how]+=float(bank[how].sum())
        b=metric(h,cost,line(h,fee),fee)
        stats.update(n=len(fee),linear=float(b.sum()),win=int((bank['policy']<b-1.e-5).sum()))
        if extra:
            base=torch.minimum(bank['mirror'],bank['neutral'])
            stats.update(better=int((bank['policy']<base-1.e-5).sum()),
                         worse=int((bank['policy']>base+1.e-5).sum()))
    return dict(stats,cpu=time.process_time()-start)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    if a.data:
        data,unused,panel=dataset(a)
        from collections import defaultdict
        bank=defaultdict(list)
        for r in data:
            if not r.head:bank[r.trees[0].n].append(r.trace)
        guide,tag=load(a.prices)
        require(tag['training']['config']['panel']==panel,'incompatible prices')
        token=sha(a.prices.read_bytes())
        teacher=(guide,bank)
    else:teacher=token=panel=None
    if a.initial:
        net,_=load_actor(a.initial)
        require(net.cfg==dict(width=a.width,steps=a.steps,mode=a.mode) and
                any(isinstance(v,nn.Linear) for v in net.modules()),'initial weights')
    else:net=Actor(a.width,a.steps,a.mode)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.001,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('initial','out','data','prices','until')}
    cfg.update(engine=code(),price=token,panel=panel,base=sha(a.initial.read_bytes()) if a.initial else None)
    path=a.out/'state.pt'
    a.out.mkdir(exist_ok=True,parents=True)
    track=[]
    best=None
    if path.exists():
        j=torch.load(path,map_location='cpu',weights_only=True)
        require(j['config']==cfg,'changed experiment')
        net.load_state_dict(j['net'])
        opt.load_state_dict(j['optimizer'])
        track,best=j['history'],j['best']
        print('resumed',len(track),flush=True)
    else:save_actor(a.out/'initial.safetensors',net,dict(config=cfg,epoch=-1))
    print('model',sha(raw(cfg)),sum(p.numel() for p in net.parameters()),flush=True)
    for j in range(len(track),a.epochs):
        for g in opt.param_groups:
            g['lr']=a.lr*(.15+.85*math.cos(math.pi*j/(2*a.epochs))**2)
        fit=train(a,net,opt,teacher,j)
        valid=assess(a,net,teacher)
        score=(valid['policy']+.2*valid['raw'])/valid['linear']
        if best is None or score<best[0]:
            best=(score,j)
            m=dict(config=cfg,epoch=j)
            save_actor(a.out/'best.safetensors',net,m)
            save_actor(a.out/'int8.safetensors',net,m,True)
        track.append(dict(train=fit,valid=valid,peak=resource.getrusage(0).ru_maxrss))
        temp=path.with_suffix('.tmp')
        torch.save(dict(config=cfg,net=net.state_dict(),optimizer=opt.state_dict(),history=track,best=best),temp)
        temp.replace(path)
        print('epoch',j,round(fit['loss']/fit['batch'],4),
              round(valid['policy']/valid['linear'],6),round(valid['raw']/valid['linear'],6),
              best[1],round(fit['cpu']+valid['cpu'],3),track[-1]['peak'],flush=True)
        if j+1==a.until:return
    tests={}
    for name in ['initial','best','int8']:
        trained,meta=load_actor(a.out/(name+'.safetensors'))
        result=assess(a,trained,teacher,True)
        tests[name]=result
        print(name,result,flush=True)
    require(tests['best']['policy']==track[best[1]]['valid']['policy'],'replay')
    (a.out/'metrics.json').write_bytes(raw(dict(config=cfg,history=track,best=best,test=tests))+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    for k in ('initial','data','prices'):p.add_argument('--'+k,type=Path)
    p.add_argument('--mode',choices=('full','blind','nomessages'),default='full')
    for k,v in dict(epochs=20,batch=8,updates=32,validate=7,seed=31640,lr=.004,steps=5,width=24,
                    until=0,n=256).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--partial',action='store_true')
    run(p.parse_args())
