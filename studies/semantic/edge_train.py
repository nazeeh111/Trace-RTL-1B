"""Fit the inverse edit model, recover training, and check emitted circuits."""
from edge_net import (Path,sha,raw,cpu,require,np,Counter,defaultdict,pack,unpack,pair,
                argparse,lru_cache,boot,Effects,FIXED,gen,reverse_state,goal,
                digest,resource,json,Inverse,train_loss,batch,export,restore,torch,MODES,Cases)
import edge_net
from intervention import orient,Rule,switch,truth
import time,math,os


def code():return sha(Path(__file__).read_bytes()+edge_net.code().encode())


def certify(key,s,j,t,h):
    r=unpack(key)
    written=pack(switch(r,s[j],t))
    original=truth(key)
    after=truth(written)
    require(np.array_equal(original,after[:len(original)]),'old function lost')
    result=orient(Rule(0,*pair(h),0,0),after[len(original):])
    return written,any(v.any() for v in result)


@torch.inference_mode()
def evaluate(net,data,jobs,volume=8):
    report=Counter()
    traces=[]
    start=cpu()
    by_parent=defaultdict(list)
    for i,h in jobs:by_parent[i].append(h)
    for i,tasks in by_parent.items():
        plan,_=data.rows(i)
        sites=list(edge_net.patch_data.holes(unpack(data.keys[i])))
        signals,_,answers=data.episode(i)
        for h in tasks:
            obs=torch.from_numpy((signals[:,None,:,:]|goal(h)[None,:,None,:]).astype(np.int64))
            scores=net.rank(obs).numpy()
            require(len(scores)==len(plan) and np.isfinite(scores).all(),'neural scores')
            idx=np.argsort(-scores,kind='stable')
            allowed=set(answers[h])
            rank=next(j for j,k in enumerate(idx) if k in allowed)
            solved=False
            selected=[]
            for k in idx[:volume]:
                j,t=map(int,plan[k])
                out,ok=certify(data.keys[i],sites,j,t,h)
                require(ok==(k in allowed),'interpreter disagreement')
                selected.append((int(k),out.hex(),ok))
                if ok:solved=True;break
            report.update(requests=1,first=int(rank==0),three=int(rank<3),eight=int(solved),
                    checked=len(selected),mrr=1/(rank+1),total=len(plan),answers=len(allowed))
            traces.append([i,h,rank,selected])
    return dict(report,stamp=sha(raw(traces)),cpu=cpu()-start),traces


def install(d,name,item):
    f=d/name
    b=raw(item)+b'\n'
    if f.exists():require(f.read_bytes()==b,'changed result')
    else:
        tmp=f.with_suffix('.part')
        tmp.write_bytes(b)
        tmp.replace(f)


def train(a,mode,seed,data,tasks):
    torch.manual_seed(seed)
    start=cpu()
    wall=time.monotonic()
    net=Inverse(mode,a.hidden)
    plan=dict(code=code(),seed=seed,policy=net.spec,training=data.digest,
         rate=a.lr,steps=a.steps,choices=a.choices,batch=a.batch,holdout='development',n=len(tasks))
    folder=a.folder/(mode+'-'+str(seed))
    folder.mkdir(parents=True,exist_ok=True)
    state=folder/'resume.pt'
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    series=[]
    if state.exists():
        data0=torch.load(state,map_location='cpu',weights_only=True)
        require(data0['plan']==plan,'different training plan')
        net.load_state_dict(data0['state'])
        opt.load_state_dict(data0['opt'])
        series=data0['series']
    print('begin',mode,seed,len(series),sum(p.numel() for p in net.parameters()),sha(raw(plan)),flush=True)
    for j in range(1+len(series),1+a.steps):
        t=cpu()
        rate=a.lr*(.1+.9*math.cos(.5*math.pi*(j-1)/a.steps)**2)
        for g in opt.param_groups:g['lr']=rate
        rng=np.random.default_rng(seed+10607*j)
        draw=batch(a,rng,data)
        loss=train_loss(net,draw,rng)
        require(torch.isfinite(loss),'loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        series.append([j,float(loss.detach()),cpu()-t])
        if not j%100 or j==a.steps or j==a.pause:
            tmp=state.with_suffix('.building')
            torch.save(dict(plan=plan,state=net.state_dict(),opt=opt.state_dict(),series=series),tmp)
            tmp.replace(state)
            print('step',mode,seed,j,round(np.mean([v[1] for v in series[-100:]]),5),
                  round(cpu()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
            if a.pause==j and j<a.steps:return
    info={}
    for label,q in [('net',False),('net.int8',True)]:
        path=folder/(label+'.safetensors')
        info[label]=export(net,path,plan,q)
        restored,meta=restore(path)
        require(meta['plan']==plan and (q or torch.equal(net(),restored())),'export')
    result,rows=evaluate(restored,data,tasks)
    install(folder,'choices.json',rows)
    install(folder,'training.json',dict(plan=plan,steps=series,fit_cpu=sum(v[2] for v in series),
         parameters=sum(p.numel() for p in net.parameters()),test=result,int8=info['net.int8'],
         fp32=info['net'],peak_kib=resource.getrusage(0).ru_maxrss,cpu=cpu()-start,
         last_session_wall=time.monotonic()-wall))
    print('dev',mode,seed,result,round(cpu()-start,4),flush=True)


def run(a):
    boot()
    t=cpu()
    data=Cases(a.data)
    jobs=data.audit(1,a.n)
    require(1<=a.batch<=128 and 2<=a.choices<=64 and a.steps and len(jobs)==a.n,'budget')
    print('loaded',data.digest,len(data.keys),len(data.labels),len(jobs),cpu()-t,flush=True)
    for seed in a.seeds:
        for name in a.modes:train(a,name,seed,data,jobs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--seeds',nargs='+',type=int,default=[11939])
    for k,v in dict(steps=800,hidden=48,batch=12,choices=12,lr=.018,n=192,pause=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())

