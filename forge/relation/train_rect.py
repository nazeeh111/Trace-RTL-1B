"""Learn a sequence of exact product rectangles from complete circuits."""
from rect_policy import (KIND,signature,Network,torch,nn,quantize_model,read,Counter,Path,
                         moves,padded,decode,np,math,original)
from rectangles import check_graph,realize,Matrix
from rect_teacher import config,sha,dump
from package import store
from collections import defaultdict
import time,random,resource,json,shutil,argparse

OBJECTIVES=['physical','imitation','structure','shuffle','local','delay','nominal']

def trajectories(t,seed,labels):
    """The distribution of observed prefixes is independent of measured cost."""
    if not labels:return
    paths=[(r['program'][0],tuple(r['program'][1])) for r in labels]
    if paths[0]!=original(t):raise ValueError('different teacher')
    rng=random.Random(seed)
    prefixes=[(None,())]
    alternate=rng.choice(paths)
    for phase,steps in (paths[0],alternate):
        order=list(steps)
        rng.shuffle(order)
        for j in range(1,min(len(order),7)):
            prefix=(phase,tuple(sorted(order[:j])))
            if prefix not in prefixes:prefixes.append(prefix)
    physical=[r['area'] if r['slack']>=0 else 100000. for r in labels]
    shuffled=physical.copy();rng.shuffle(shuffled)
    rows=[]
    for i,r in enumerate(labels):
        score=physical[i]
        # The first compatible completion gives the supervised target.
        # All alternatives, including dominated costs, are retained.
        rows.append((score,i+1,r['graph'][0]+.01*r['graph'][1],shuffled[i],score,
                     score*max(.05,(2.-r['slack']))**.6,r['estimate'][0]+.01))
    for phase,seq in prefixes:
        observation=moves(t,(phase,seq))
        if observation is None:continue
        keys=observation[0]
        idx={k:i for i,k in enumerate(keys)}
        regret=np.full((len(keys),len(OBJECTIVES)),np.inf,np.float32)
        for (inv,plan),cost in zip(paths,rows,strict=True):
            if seq and (phase!=inv or not set(seq)<=set(plan)):continue
            for k in plan:
                if (inv,k) in idx:
                    j=idx[(inv,k)]
                    regret[j]=np.minimum(regret[j],cost)
        if not np.isfinite(regret).any():raise ValueError('empty supervision')
        regret=np.log(regret/regret.min(0))
        yield observation,regret

def prepare(args):
    cfg,groups=config(args.data,args.count,args.step)
    stats={}
    sets={}
    history=[]
    for fold in ('dev','fit'):
        tasks=groups[fold]
        if args.preview:tasks=tasks[:args.preview]
        total=Counter()
        buckets=defaultdict(list)
        for lo in range(0,len(tasks),args.step):
            path=args.maps/f'{fold}-{lo:05d}.json'
            rec=json.loads(path.read_text())
            if rec['meta']!=cfg or rec['offset']!=lo or rec['fold']!=fold:raise ValueError('different task')
            batch=tasks[lo:lo+args.step]
            if len(rec['rows'])!=len(batch) and (not args.preview or len(rec['rows'])<len(batch)):
                raise ValueError('incomplete block')
            for (key,seed,t),row in zip(batch,rec['rows'][:len(batch)],strict=True):
                if row['key']!=key:raise ValueError('task identity')
                history.append(sha(dump(row)))
                labels=row['candidates']
                total.update(tasks=1,covered=int(bool(labels)),programs=len(labels))
                for r in labels:
                    g=realize(t,r['program'])
                    check_graph(t,g)
                    if sha(g.binary())!=r['digest'] or not r['area']>0 or not -100<r['slack']<=2:
                        raise ValueError('training record')
                for obs,regret in trajectories(t,seed,labels):
                    k=len(obs[0])
                    total.update(states=1,tokens=k,known=int(np.isfinite(regret[:,0]).sum()))
                    buckets[((k+7)//8)*8].append((obs,regret))
        packed={}
        for k,b in buckets.items():
            inputs=padded([entry[0] for entry in b],k)
            targets=torch.full((len(b),k,len(OBJECTIVES)),torch.inf)
            for i,(_,r) in enumerate(b):targets[i,:len(r),:]=torch.from_numpy(r)
            packed[k]=(*inputs,targets)
            b.clear()
        stats[fold]=dict(total)
        sets[fold]=packed
    return sets,dict(sets=stats,meta=cfg,preview=args.preview,examples=sha(dump(history)))

def schedule(groups,batch,seed):
    rng=torch.Generator().manual_seed(seed)
    steps=[(k,ids) for k in sorted(groups) for ids in torch.randperm(len(groups[k][0]),generator=rng).split(batch)]
    random.Random(seed).shuffle(steps)
    return steps

def objective(net,x,e,mask,labels,mode):
    gain=labels[...,OBJECTIVES.index(mode)]
    good=gain<1e-6
    support=torch.isfinite(gain)
    logp,delta=net(x,e,mask)
    score=-(logp*good).sum(1)/good.sum(1)
    any_good=-logp.masked_fill(~good,-1.e4).logsumexp(1)
    error=(torch.nn.functional.smooth_l1_loss(delta,4.*gain.clamp_max(1.),reduction='none')*support).sum(1)/support.sum(1)
    loss=.65*any_good+.35*score+.25*error
    pick=logp.argmax(1,keepdim=True)
    reward=labels[:,:,0].gather(1,pick).flatten()
    stats=Counter(loss=float(loss.sum().detach()),hit=int(good.gather(1,pick).sum()),
                  actions=int(mask.sum()),states=len(x),measured=int(torch.isfinite(reward).sum()),
                  optimal=int((reward<1.e-6).sum()))
    return loss.mean(),stats

def epoch(groups,net,batch,seed,opt=None):
    net.train(opt is not None)
    total=Counter()
    with torch.set_grad_enabled(opt is not None):
        for k,ix in schedule(groups,batch,seed):
            x,e,mask,y=(v.index_select(0,ix) for v in groups[k])
            loss,stats=objective(net,x,e,mask,y,net.mode if opt is not None else 'physical')
            if not torch.isfinite(loss):raise ArithmeticError('nonfinite loss')
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            total.update(stats)
    return dict(total,mean=total['loss']/total['states'])


def save(f,state):
    tmp=f.with_suffix('.part')
    torch.save(state,tmp);tmp.replace(f)

def train(folder,args,seed,method,sets,source):
    torch.manual_seed(seed)
    cfg=dict(hidden=args.hidden,mode=method)
    net=Network(**cfg)
    initial=sets['fit']
    net.fit(torch.cat([v[0][v[2]] for v in initial.values()]))
    meta=dict(kind=KIND,config=cfg,features=signature(),training=sha(Path(__file__).read_bytes()),
              seed=seed,data=source['examples'],epochs=args.epochs,rate=args.rate,batch=args.batch,
              parameters=sum(v.numel() for v in net.parameters()),selection='fixed-final')
    folder.mkdir(exist_ok=True,parents=True)
    report=folder/'report.json'
    if report.exists():
        if meta!=json.loads(report.read_text())['identity']:raise ValueError('experiment changed')
        return
    opt=torch.optim.AdamW(net.parameters(),lr=args.rate,weight_decay=.01)
    state=folder/'resume.pt'
    history=[]
    prev=[0.,0.]
    if state.exists():
        old=torch.load(state,weights_only=True,map_location='cpu')
        if meta!=old['identity']:raise ValueError('restart mismatch')
        net.load_state_dict(old['net']);opt.load_state_dict(old['optimizer'])
        history=old['log'];prev=history[-1]['time']
    else:store(folder/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
    t=time.process_time();w=time.monotonic()
    def elapsed():return [time.process_time()-t+prev[0],time.monotonic()-w+prev[1]]
    for j in range(len(history),args.epochs):
        opt.param_groups[0]['lr']=args.rate*(.10+.90*math.cos(math.pi*j/(2*args.epochs))**2)
        fit=epoch(initial,net,args.batch,seed*1000+j,opt)
        dev=epoch(sets['dev'],net,args.batch,1003)
        best=dev['mean']<min([r['dev']['mean'] for r in history]+[math.inf])
        history.append(dict(epoch=j+1,fit=fit,dev=dev,time=elapsed()))
        if best:store(folder/'best.safetensors',net.state_dict(),dict(meta,epoch=j+1,selection='aux-dev'))
        save(state,dict(identity=meta,net=net.state_dict(),optimizer=opt.state_dict(),log=history))
        print(method,seed,j+1,round(fit['mean'],4),round(dev['mean'],4),dev['optimal'],
              dev['measured'],list(map(round,elapsed())),flush=True)
        if args.until and j+1>=args.until:return
    end=store(folder/'final.safetensors',net.state_dict(),dict(meta,epoch=args.epochs))
    quant=epoch(sets['dev'],quantize_model(net),args.batch,1003)
    wall=elapsed()
    result=dict(identity=meta,log=history,source=source,final=end,dev_int8=quant,time=wall,
        fit_tokens_per_cpu_second=sum(t['fit']['actions'] for t in history)/wall[0],
        fit_tokens_per_wall_second=sum(t['fit']['actions'] for t in history)/wall[1],
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tmp=report.with_suffix('.writing')
    tmp.write_bytes(dump(result)+b'\n')
    tmp.replace(report)

def run(a):
    torch.set_num_threads(1)
    if shutil.disk_usage(a.out.parent).free<2<<30:raise OSError('disk reserve')
    if not 1<=a.epochs<=200 or a.preview<0 or not set(a.methods)<=set(OBJECTIVES):raise ValueError('recipe')
    t=time.process_time();w=time.monotonic()
    sets,source=prepare(a)
    source.update(setup=[time.process_time()-t,time.monotonic()-w])
    print('loaded',source,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    for seed in a.seeds:
        for method in a.methods:
            train(a.out/f'{method}-{seed}',a,seed,method,sets,source)
            if a.until:return
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','maps','out'):p.add_argument(k,type=Path)
    for k,n in dict(count=12,step=12,epochs=12,hidden=40,batch=96,until=0,preview=0).items():
        p.add_argument('--'+k,type=int,default=n)
    p.add_argument('--rate',type=float,default=.003)
    p.add_argument('--methods',nargs='+',default=['physical','imitation','structure','shuffle','local','delay'])
    p.add_argument('--seeds',nargs='+',type=int,default=[139,431,907])
    run(p.parse_args())

