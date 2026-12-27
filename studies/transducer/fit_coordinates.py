"""Train the bit generator on exact layered counterfactuals without RL."""
from predictor import (Encoder,Inputs,F,torch,nn,add,long,softmax,collect,index,emit,restore,
                 publish,code as network,math,np,ints,require,sha,raw,Path)
from pullback import (labeling,database,validate,config,load,unpack,reconstruct)
from oracle import (header,connect,Counter,spec,unpack as teacher,construct)
from train import write
import argparse,json,time,resource,random


def code():return sha(Path(__file__).read_bytes()+network().encode())


def dataset(a):
    book=load(a.book)
    x=database(a.inputs)
    validate(x,config(book))
    y=connect(a.teacher)
    cfg=header(y)
    require(cfg==spec(book,cfg['limit'],cfg['seed']),'changed labels')
    stamp=[]
    samples=[]
    for part,limit in [('train',a.train),('selection',a.valid)]:
        rows=[]
        for i,row in enumerate(book['parts'][part][:limit]):
            key=(part,i,row['digest'])
            inp=x.execute('select blob from features where fold=? and idx=? and digest=?',key).fetchone()
            ans=y.execute('select data from sample where fold=? and idx=? and digest=?',key).fetchone()
            require(inp and ans,'incomplete training data '+part+' '+str(i))
            stamp.append([*key,sha(inp[0]),sha(ans[0])])
            r=unpack(inp[0])
            target=teacher(ans[0])
            r.update(labeling(r,target))
            r['seed']=int(row['digest'][:12],16)
            r['row']=row
            if part=='selection':r['trial']=target
            rows.append(r)
        require(len(rows)==limit,'incomplete split')
        samples.append(rows)
    return *samples,sha(raw(stamp))


def batches(rows,a,epoch,fit):
    pool=list(rows)
    if fit:random.Random(a.seed*241+epoch).shuffle(pool)
    batch=[];n=0
    for r in pool:
        m=len(r['x'])
        if batch and (n+m>a.nodes or len(batch)>=a.batch):
            yield batch
            batch=[];n=0
        batch.append(r);n+=m
    if batch:yield batch


class Targets:
    def __init__(self,data,rows,a,fit):
        groups=np.array([len(r['boundary']) for r in rows])
        self.bit=index(rows,'used',data.sizes)
        self.program=index(rows,'code',groups)
        self.sizes=groups
        self.count=int(groups.sum())
        lengths=np.array([len(r['state']) for r in rows])
        self.n=int(lengths.sum())
        self.bound=index(rows,'boundary',lengths)
        self.mask=torch.bincount(self.bound,minlength=self.n)>0
        self.len=int(self.mask.sum())
        self.unit=(~data.fixed).float()
        self.truth=torch.from_numpy(collect(rows,'regrets')[:,0])
        source=self.truth
        if fit:
            if a.lesson in ('now','prefix'):
                source=torch.from_numpy(collect(rows,'regrets')[:,1 if a.lesson=='now' else 2])
            if a.lesson=='shuffled':
                targets=[]
                for r in rows:
                    x=r['regrets'][:,0].copy()
                    rng=np.random.default_rng(r['seed'])
                    for j in np.unique(r['boundary']):
                        selected=r['boundary']==j
                        x[selected]=rng.permutation(x[selected])
                    targets.append(x)
                source=torch.from_numpy(np.concatenate(targets))
        self.goal=softmax(-source/a.temperature,self.bound,self.n)
        self.bits=add(self.goal[self.program],self.bit,data.n).clamp(0.,1.)
        self.pos=self.bits.sum().clamp_min(1.)

    def logits(self,z):
        # Independent Bernoulli coordinates, conditioned on each
        # training menu, reduce to a sum of selected log-odds.
        return add(z[self.bit],self.program,self.count)

    def loss(self,z):
        prob=softmax(self.logits(z),self.bound,self.n)
        reg=F.binary_cross_entropy_with_logits(z,self.bits,reduction='none')
        rank=-(self.goal*torch.log(prob.clamp_min(1.e-15))).sum()/self.len
        return rank+.38*(self.unit*reg).sum()/self.pos

    def score(self,z):
        values=self.logits(z)
        highs=values.new_full((self.n,),-torch.inf).scatter_reduce_(0,self.bound,values,'amax')
        idx=torch.arange(self.count)
        pick=torch.where(values==highs[self.bound],idx,self.count)
        chosen=idx.new_full((self.n,),self.count).scatter_reduce_(0,self.bound,pick,'amin')
        optimum=self.truth[chosen[self.mask]]
        return dict(sites=self.len,correct=int((optimum==0.).sum()),regret=int(optimum.sum()))


def emit_costs(rows,z,counters):
    cursor=0
    for r in rows:
        n=len(r['x'])
        codes=emit(r,z[cursor:cursor+n])
        cursor+=n
        trial=r['trial']
        w=reconstruct(r['row'])
        g,summary=construct(w,codes)
        missing=sum(list(code) not in choices for code,choices in zip(codes,trial['menus'],strict=True))
        cheap=min(trial['standard'].values())
        chosen=summary['units']
        counters.update(held=len(w.stages)-1,unseen_codes=missing,new_program=missing>0,
                   direct=chosen,binary=trial['standard']['binary'],strong=cheap,
                   optimal=trial['optimal'],greedy=trial['greedy'],wins=chosen<cheap,
                   losses=chosen>cheap,beats=chosen<trial['optimal'],coordinates=summary['coordinates'],
                   hits=chosen<trial['greedy'])
    require(cursor==len(z),'batch shape')


def epoch(net,optimizer,rows,a,j,full=False):
    train=optimizer is not None
    net.train(train)
    stats=Counter()
    for items in batches(rows,a,j,train):
        data=Inputs(items)
        targets=Targets(data,items,a,train)
        if train:optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            output=net(data)
            obj=targets.loss(output[-1])+.18*torch.stack([targets.loss(v) for v in output[:-1]]).mean()
            require(bool(torch.isfinite(obj)),'training loss')
            if train:
                obj.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
                optimizer.step()
        z=output[-1].detach()
        stats.update(n=len(items),loss=float(obj.detach())*len(items),nodes=data.n,
                     edges=len(data.send),**targets.score(z))
        if full:emit_costs(items,z.numpy(),stats)
    return dict(stats,objective=stats['loss']/stats['n'],accuracy=stats['correct']/stats['sites'])


def report(r):
    return [round(r[k],4) for k in ('objective','accuracy','regret','binary','strong','greedy','direct',
          'optimal','wins','losses','unseen_codes') if k in r]


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic();tick=time.process_time()
    fit,valid,identity=dataset(a)
    net=Encoder(a.width,a.depth,a.mode)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('book','inputs','teacher','out','stop')}
    cfg.update(version=code(),training=identity,parameters=sum(x.numel() for x in net.parameters()))
    sig=sha(raw(cfg))
    print('cohort',sig,cfg['parameters'],len(fit),len(valid),a.lesson,a.mode,flush=True)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    save=out/'state.pt'
    scores=out/'scores.json'
    records=[]
    if save.exists():
        last=torch.load(save,map_location='cpu',weights_only=True)
        require(last['key']==sig,'changed training')
        net.load_state_dict(last['net'])
        opt.load_state_dict(last['opt'])
        records=last['logs']
    else:publish(net,out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for j in range(len(records),a.epochs):
        for g in opt.param_groups:g['lr']=a.lr*(.12+.88*math.cos(.5*math.pi*j/a.epochs)**2)
        step=epoch(net,opt,fit,a,j)
        test=epoch(net,None,valid,a,j,full=j+1==a.epochs or (j+1)%a.every==0)
        rec=dict(train=step,valid=test,cpu=time.process_time()-tick,wall=time.monotonic()-start,
                 peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
        records.append(rec)
        tmp=save.with_suffix('.part')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),key=sig,logs=records),tmp)
        tmp.replace(save)
        write(scores,dict(cfg=cfg,logs=records))
        print('epoch',j,report(step),report(test),round(rec['cpu'],3),rec['peak_kib'],flush=True)
        tick=time.process_time();start=time.monotonic()
        if a.stop and j+1==a.stop:break
    if len(records)==a.epochs:
        for label in ('last','int8'):
            publish(net,out/(label+'.safetensors'),dict(cfg=cfg,epoch=a.epochs-1),label=='int8')
        checks={}
        for label in ('initial','last','int8'):
            path=out/(label+'.safetensors')
            actor,info=restore(path)
            require(info['meta']['cfg']==cfg,'incorrect validation record')
            result=epoch(actor,None,valid,a,a.epochs-1,full=True)
            if label=='last':require(result==records[-1]['valid'],'replay difference')
            checks[label]=dict(result=result,sha256=sha(path.read_bytes()))
        write(scores,dict(cfg=cfg,logs=records,checkpoints=checks,audit_cpu=time.process_time()-tick,
                          audit_wall=time.monotonic()-start))
        print('complete',{k:report(v['result']) for k,v in checks.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','inputs','teacher','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['full','local','forward','uncoupled'],default='full')
    p.add_argument('--lesson',choices=['future','now','prefix','shuffled'],default='future')
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--temperature',type=float,default=4.)
    for k,v in dict(seed=173,epochs=14,train=3728,valid=250,nodes=6200,batch=24,stop=0,
                     width=32,depth=2,every=4).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(4<=a.train<=3728 and 4<=a.valid<=250 and 1<=a.epochs<=100 and
            0<a.temperature<100 and 1<=a.every and a.batch>0 and a.nodes>0,'configuration')
    train(a)
