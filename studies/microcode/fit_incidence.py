"""Fit a gate constructor on verified sparse relations. No RTL input."""
from incidence import (check,sha,raw,Path,torch,nn,F,np,input_table,tensor,Problem,save,
                      restore,Policy,Counter,code as architecture)
from lesson import read,metadata,table,time,resource,argparse,json,random,defaultdict
import math
from collections import OrderedDict


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


def materialize(batch,prior):
    rows=[]
    t=[]
    goal=[]
    ready=[]
    for j,(x,y,axes,step,left,charge,choices) in enumerate(batch):
        mask=y[0]|y[1]|y[2]|y[3]
        p=Problem(tuple(x),tuple(y),mask)
        rows.append((p.inputs,p))
        t.append(axes)
        goal.append([left,charge,step])
        ready.extend((j,key) for key in choices)
    x,r=tensor(rows)
    a=input_table(rows,t)
    p=torch.from_numpy(prior.astype(np.float32)) if prior is not None else torch.zeros(x.shape[:2])
    check(x.shape[:2]==p.shape,'prior shape')
    y=torch.zeros(r.shape[:3],dtype=torch.bool)
    u,v=torch.tensor(ready).T
    y.flatten(1)[u,v]=True
    check(bool((y*(r[:,:,:,0]==0)).sum()==0) and y.flatten(1).any(1).all(),'impossible label')
    return x,r,*a,p,torch.tensor(goal),y


class Examples:
    def __init__(self,a):
        self.db=table([a.data])[0]
        self.meta=json.loads(metadata(self.db))
        chunk=self.meta['chunk']
        check(0<a.train<a.end and a.end%chunk==a.train%chunk==0,'train bounds')
        check(a.noprior or self.meta['assets'],'prior unavailable')
        self.train=list(range(0,a.train,chunk))
        self.valid=list(range(a.train,a.end,chunk))
        self.memory=a.memory*1024**2
        self.cache=OrderedDict()
        self.size=0
        records=self.db.execute('select i,n,m,h from states where i<? order by i,n',(a.end,)).fetchall()
        check(sorted(set(i for i,*_ in records))==self.train+self.valid,'missing training rows')
        self.sig=sha(raw([self.meta,records]))
        self.batches=a.batch

    def load(self,i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i][0]
        result=[]
        for n,batch,scores in read(self.db,i):
            for k in range(0,len(batch),self.batches):
                values=materialize(batch[k:k+self.batches],scores[k:k+self.batches] if scores is not None else None)
                result.append(values)
        amount=sum(t.numel()*t.element_size() for row in result for t in row)
        while self.cache and self.size+amount>self.memory:
            self.size-=self.cache.popitem(last=False)[1][1]
        if amount<=self.memory:
            self.cache[i]=result,amount
            self.size+=amount
        return result


def standard(net,data):
    norm=0
    mu=sq=0.
    for i in data.train:
        for x,*_ in data.load(i):
            z=x.flatten(0,1).double()
            mu=mu+z.sum(0)
            sq=sq+z.square().sum(0)
            norm+=len(z)
        if norm>256000:break
    mu/=norm
    net.mu.copy_(mu)
    net.sd.copy_((sq/norm-mu.square()).clamp_min(.0016).sqrt())


def objective(net,b,a):
    x,r,rows,signs,actions,prior,goal,y=b
    z,h,value=net(x,r,(rows,signs,actions),prior)
    use=h.masked_fill(r[:,:,:,0]==0,-1.e4).log_softmax(-1)
    joint=(z.unsqueeze(2)+use).flatten(1).log_softmax(-1)
    label=y.flatten(1)
    mass=joint.masked_fill(~label,-1.e4).logsumexp(1)
    diverse=(joint*label).sum(1)/label.sum(1)
    left,charge,step=goal.T
    scale=torch.where(step==0,a.root,1.)
    hit=label.gather(1,joint.argmax(1,keepdim=True)).squeeze(-1)
    gate=y.any(2).gather(1,z.argmax(1,keepdim=True)).squeeze(-1)
    agreed=y.any(2).gather(1,prior.argmax(1,keepdim=True)).squeeze(-1)
    target=torch.stack((left/5.,charge/18.),1)
    aux=F.smooth_l1_loss(value,target,beta=.2)
    loss=-(scale*((1.-a.uniform)*mass+a.uniform*diverse)).mean()+a.value*aux
    counts=Counter(states=len(z),actions=z.numel(),inputs=2*len(z)*signs.shape[1],hits=int(hit.sum()),
                  gate=int(gate.sum()),baseline=int(agreed.sum()) if net.cfg['prior'] else 0,
                  first=int((step==0).sum()),first_hits=int(((step==0)&hit).sum()),
                  cost=float((value[:,1].detach()*18-charge).abs().sum()),
                  loss=loss.item()*len(z),updates=1)
    return loss,counts


def epoch(net,opt,data,a,j):
    t=time.process_time()
    net.train(opt is not None)
    rng=random.Random(a.seed*577+j)
    indices=(data.train if opt else data.valid).copy()
    if opt:rng.shuffle(indices)
    total=Counter()
    with torch.set_grad_enabled(opt is not None):
        for index in indices:
            group=data.load(index).copy()
            if opt:rng.shuffle(group)
            for b in group:
                loss,s=objective(net,b,a)
                check(math.isfinite(s['loss']),'loss')
                if opt:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                total.update(s)
    total['cpu']=time.process_time()-t
    return dict(total)


def summary(t):
    n=t['states']
    return [round(x,4) for x in (t['loss']/n,t['hits']/n,t['gate']/n,t['baseline']/n,
        t['first_hits']/max(t['first'],1),t['cost']/n,t['cpu'])]


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    wall=time.monotonic()
    data=Examples(a)
    opts={k:v for k,v in vars(a).items() if k not in ('data','out','stop','memory')}
    cfg=dict(version=code(),source=data.sig,prior={} if a.noprior else data.meta['assets'],**opts)
    model=Policy(a.width,a.rank,a.rounds,not a.norows,not a.noprior,not a.nolocal)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.012)
    n=sum(t.numel() for t in model.parameters())
    print(sha(raw(cfg)),data.sig,n,flush=True)
    file=a.out/'resume.pt'
    a.out.mkdir(parents=True,exist_ok=True)
    if file.exists():
        s=torch.load(file,map_location='cpu',weights_only=True)
        check(s['cfg']==cfg,'resume settings or code changed')
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        torch.random.set_rng_state(s['rng'])
        history=s['history']
    else:
        history=[]
        standard(model,data)
        save(a.out/'initial.safetensors',model,cfg)
    for j in range(len(history),a.epochs):
        opt.param_groups[0]['lr']=a.lr*(.65+.35*math.cos(math.pi*j/a.epochs))
        fit=epoch(model,opt,data,a,j)
        val=epoch(model,None,data,a,j)
        history.append(dict(epoch=j,train=fit,valid=val))
        print(j,summary(fit),summary(val),round(model.strength.item(),4),flush=True)
        tmp=file.with_suffix('.partial')
        torch.save(dict(cfg=cfg,model=model.state_dict(),opt=opt.state_dict(),history=history,
                        rng=torch.random.get_rng_state()),tmp)
        tmp.replace(file)
        if j+1==a.stop:return
    checks={}
    for k in ('initial','last','int8'):
        f=a.out/(k+'.safetensors')
        if k!='initial':save(f,model,cfg,k=='int8')
        test,info=restore(f)
        check(info['meta']==cfg,'incompatible export')
        v=epoch(test,None,data,a,a.epochs)
        checks[k]=dict(sha=sha(f.read_bytes()),valid=v)
        print(k,summary(v),flush=True)
    outcome=dict(cfg=cfg,parameters=n,history=history,checks=checks,last_invocation_cpu=time.process_time()-start,
                 last_invocation_wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss)
    (a.out/'metrics.json').write_bytes(raw(outcome)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    for k in ('norows','noprior','nolocal'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(train=112,end=128,width=56,rank=24,rounds=2,batch=112,epochs=12,memory=96,stop=0,
                    seed=902,root=1.8,lr=.002,uniform=.25,value=.35).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
