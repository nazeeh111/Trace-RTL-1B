"""Value supervision for composing previously unseen state codes.

At each possible cut, the two-sided DP regret minus prefix regret is
the future decoder cost to within a cut-dependent additive constant.
Learn bit prices that explain *differences* in this return function.
The current code's incremental cost can then be charged exactly where
it is used. No gradient through a physical tool or policy update.
"""
from fit_coordinates import (dataset,batches,Targets,collect,torch,Encoder,Inputs,write,Path,add,F,
                  sha,raw,Counter,time,require,math,nn,publish,restore,random,resource,argparse,
                  reconstruct,code as training)
from supply import stream,code as greedy


def code():
    return sha(Path(__file__).read_bytes()+training().encode()+greedy().encode())


class Returns:
    def __init__(self,data,items,a,fit):
        self.t=Targets(data,items,a,False)
        t=self.t
        self.cuts=t.bound
        self.n=t.n
        self.total=torch.bincount(self.cuts,minlength=self.n).float().clamp_min(1.)
        self.base=data.prior
        costs=torch.from_numpy(collect(items,'regrets'))
        target=costs[:,2]-costs[:,0]
        if fit and a.lesson=='shuffle':
            off=0
            for r in items:
                block=r['boundary']
                rng=random.Random(r['seed'])
                for j in range(len(r['state'])):
                    ids=(block==j).nonzero()[0].tolist()
                    if len(ids):
                        indices=[v+off for v in ids]
                        target[indices]=target[rng.sample(indices,len(indices))]
                off+=len(block)
        if fit and a.lesson=='both':target=-costs[:,0]
        self.truth=self.center(target/4.)
        self.fee=costs[:,2]/4.

    def center(self,v):
        mid=add(v,self.cuts,self.n)/self.total
        return v-mid[self.cuts]

    def value(self,z):return self.center(self.t.logits(z-self.base))

    def loss(self,z):
        v=self.value(z)
        err=F.smooth_l1_loss(v,self.truth,reduction='none')
        return (err/self.total[self.cuts]).sum()/self.t.len+.002*(z-self.base).square().mean()

    def report(self,z):
        t=self.t
        v=self.value(z)
        score=v-self.fee
        best=z.new_full((t.n,),-torch.inf).scatter_reduce_(0,self.cuts,score,'amax')
        idx=torch.arange(len(v))
        win=torch.where(score==best[self.cuts],idx,len(v))
        selected=idx.new_full((t.n,),len(v)).scatter_reduce_(0,self.cuts,win,'amin')
        missed=t.truth[selected[t.mask]]
        return dict(regret=int(missed.sum()),correct=int((missed==0).sum()),sites=t.len,
                    samples=len(v),absolute=float((v-self.truth).abs().sum()*4),
                    zero=float(self.truth.abs().sum()*4))


def epoch(net,opt,items,a,i):
    train=opt is not None
    net.train(train)
    bar=Counter()
    for subset in batches(items,a,i,train):
        inputs=Inputs(subset)
        target=Returns(inputs,subset,a,train)
        with torch.set_grad_enabled(train):
            history=net(inputs)
            loss=target.loss(history[-1])+.15*torch.stack([target.loss(z) for z in history[:-1]]).mean()
            require(torch.isfinite(loss),'price training divergence')
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
                opt.step()
        bar.update(n=len(subset),nodes=inputs.n,objective=float(loss.detach())*len(subset),
                   **target.report(history[-1].detach()))
    return dict(bar,loss=bar['objective']/bar['n'],explained=1.-bar['absolute']/max(1.,bar['zero']))


def policy(net,rows):
    out=Counter()
    for r in rows:
        c=reconstruct(r['row'])
        _,q=stream(c,'tail',net,features=r)
        trial=r['trial']
        cost=q['result']['units']
        out.update(n=1,optimal=trial['optimal'],units=cost,win=cost<trial['optimal'],
                   loss=cost>trial['optimal'],aig=q['result']['aig'])
    return dict(out)


def report(r):return [round(r[k],4) for k in ('loss','explained','regret','correct','sites')]


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    fit,valid,identity=dataset(a)
    net=Encoder(a.width,a.depth,a.mode)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('book','inputs','teacher','out','stop')}
    cfg.update(training=identity,version=code(),parameters=sum(v.numel() for v in net.parameters()))
    sig=sha(raw(cfg))
    print('training',sig,cfg['parameters'],a.lesson,len(fit),len(valid),flush=True)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    path=out/'recover.pt'
    scores=out/'scores.json'
    records=[]
    if path.exists():
        last=torch.load(path,map_location='cpu',weights_only=True)
        require(last['key']==sig,'changed setup')
        net.load_state_dict(last['net'])
        opt.load_state_dict(last['opt'])
        records=last['logs']
    else:publish(net,out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for i in range(len(records),a.epochs):
        t=time.process_time()
        start=time.monotonic()
        for g in opt.param_groups:g['lr']=a.lr*(.10+.90*math.cos(.5*math.pi*i/a.epochs)**2)
        result=epoch(net,opt,fit,a,i)
        check=epoch(net,None,valid,a,i)
        record=dict(fit=result,valid=check,cpu=time.process_time()-t,wall=time.monotonic()-start,
                    peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
        records.append(record)
        tmp=path.with_suffix('.part')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),key=sig,logs=records),tmp)
        tmp.replace(path)
        write(scores,dict(cfg=cfg,logs=records))
        print('epoch',i,report(result),report(check),round(record['cpu'],3),record['peak_kib'],flush=True)
        if a.stop and i+1==a.stop:return
    t=time.process_time()
    for label in ('last','int8'):
        publish(net,out/(label+'.safetensors'),dict(cfg=cfg,epoch=a.epochs-1),label=='int8')
    checks={}
    for label in ('last','int8','initial'):
        name=out/(label+'.safetensors')
        o,meta=restore(name)
        require(meta['meta']['cfg']==cfg,'checkpoint setup')
        score=epoch(o,None,valid,a,a.epochs-1)
        if label=='last':require(score==records[-1]['valid'],'verification mismatch')
        test=policy(o,valid[:a.check])
        checks[label]=dict(sha=sha(name.read_bytes()),score=score,generated=test)
        print('replay',label,report(score),test)
    write(scores,dict(cfg=cfg,logs=records,checkpoints=checks,audit_cpu=time.process_time()-t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('book','inputs','teacher','out'):p.add_argument(name,type=Path)
    p.add_argument('--mode',choices=['full','forward','uncoupled','local'],default='full')
    p.add_argument('--lesson',choices=['tail','both','shuffle'],default='tail')
    p.add_argument('--lr',type=float,default=.0025)
    for k,v in dict(width=32,depth=2,nodes=6200,batch=24,epochs=12,train=3728,valid=250,
                     check=64,seed=173,stop=0).items():p.add_argument('--'+k,type=int,default=v)
    p.set_defaults(temperature=4.)
    a=p.parse_args()
    require(0<a.lr<1. and 4<=a.train<=3728 and 4<=a.valid<=250 and a.epochs>=1,'settings')
    train(a)
