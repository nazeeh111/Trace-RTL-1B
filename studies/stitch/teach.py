"""Train a policy from priced cuts of programs found under intervention.

Only local, trusted optimizer states may be used for crash recovery.
The portable checkpoint contains tensors and configuration, never
Python objects. All retained or discarded actions are train split only.
"""
from hindsight import (Path,check,sha,code as origin,read,restore,raw,shuffled,
                        sqlite3,Counter,defaultdict,resource,argparse,os,json,time,random)
import faces
from faces import torch,nn,F,np,truth,joint,Net,WIDTH,save
import math


def code():return sha(Path(__file__).read_bytes()+(origin()+faces.version()).encode())


def write(path,payload):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(raw(payload))
    tmp.replace(path)


def checkpoint(path,payload):
    tmp=path.with_suffix(path.suffix+'.part')
    torch.save(payload,tmp)
    tmp.replace(path)


class Store:
    def __init__(self,path,fold=17):
        self.meta=json.loads(path.with_suffix('.json').read_bytes())
        self.data=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        self.fold=fold
        self.key=self.meta['identity']
        check(self.meta['version']==origin() and self.key==sha(raw(self.meta['samples'])),'ledger version')
        self.groups=defaultdict(list)
        for n,e,i,key,dg in self.meta['samples']:
            self.groups[e].append((n,e,i,key,dg))

    def get(self,group):
        n,e,i,key,dg=group
        tag,signature,payload=self.data.execute('select key,digest,payload from samples where n=? and e=? and i=?',
                                            (n,e,i)).fetchone()
        check(key==tag and dg==signature==sha(payload),'data identity')
        return read(payload)

    def batches(self,epoch,seed,batch,validation=False,stride=1):
        rng=random.Random(seed+10241*epoch)
        phase=0 if validation else epoch%len(self.groups)
        seq=self.groups[phase][::stride]
        if not validation:rng.shuffle(seq)
        for group in seq:
            n=group[0]
            # Use the same bucket for every rephasing of a given relation.
            rows=[x for x in self.get(group) if (int(sha(bytes.fromhex(x[0]))[:8],16)%self.fold==0)==validation]
            if not validation:rng.shuffle(rows)
            for pos in range(0,len(rows),batch):
                yield n,rows[pos:pos+batch]


def pack(n,rows,a,training):
    pairs=[]
    b=len(rows)
    num=n*(n-1)*10
    first=np.full((b,num),255,dtype=np.float32)
    duration=np.full_like(first,255)
    for j,(z,h,moves,length) in enumerate(rows):
        table=bytes.fromhex(z)
        check(len(table)==1<<n and length>0,'table')
        p=shuffled(restore(table),n,h)
        pairs.append((p.inputs,p))
        for position,cost,steps in moves:
            first[j,position]=cost
            duration[j,position]=steps
    x,r,q=truth(pairs,a.mode)
    legal=r[...,0]>0
    offer=torch.from_numpy(first)
    depth=torch.from_numpy(duration)
    valid=legal.flatten(1)
    check((valid|(offer==255)).all() and (offer.min(1).values<255).all(),'unavailable supervision')
    price=offer.min(1).values
    if training and a.teacher=='shuffle':
        # Exchange observed prices among actions in the exact same state.
        for j in range(b):
            ok=offer[j]<255
            values=offer[j,ok]
            offer[j,ok]=values[torch.randperm(len(values))]
    target=offer
    if training and a.teacher=='steps':target=depth
    if training and a.teacher=='all':target=(offer==255).float()
    if training and a.teacher=='first':
        first_legal=(offer<255).float().argmax(1)
        target=torch.ones_like(offer).scatter_(1,first_legal[:,None],0.)
    goal=target==target.amin(1,keepdim=True)
    return x,r,q,legal,offer,price,goal


@torch.no_grad()
def normalize(net,store,a):
    if a.mode=='faces':return
    stats=torch.zeros((2,WIDTH),dtype=torch.float64)
    size=0
    for j,(n,rows) in enumerate(store.batches(0,a.seed,a.batch,stride=max(1,len(store.groups[0])//24))):
        batch=[]
        for table,h,_,_ in rows:
            p=shuffled(restore(bytes.fromhex(table)),n,h)
            batch.append((p.inputs,p))
        x=torch.from_numpy(faces.observe(batch)[0]).reshape(-1,WIDTH).double()
        stats[0]+=x.sum(0)
        stats[1]+=x.square().sum(0)
        size+=len(x)
    mu=stats[0]/size
    net.mu.copy_(mu)
    net.sd.copy_((stats[1]/size-mu.square()).clamp_min(.0125).sqrt())


def epoch(net,opt,store,i,a,training):
    net.train(training)
    counts=Counter()
    losses=0.
    for n,rows in store.batches(i,a.seed,a.batch,not training):
        x,r,q,legal,offer,price,goal=pack(n,rows,a,training)
        with torch.set_grad_enabled(training):
            pred,v=joint(net(n,x,r,q),legal)
            z=pred.flatten(1).masked_fill(~legal.flatten(1),-1.e4)
            logits=z.log_softmax(1)
            # Train equivalent next moves together. The second term
            # distributes mass among interchangeable topological orders.
            mass=-logits.masked_fill(~goal,-1.e4).logsumexp(1)
            spread=-(logits*goal).sum(1)/goal.sum(1)
            loss=(.8*mass+.2*spread).mean()
            if training:
                cost=price/16.
                loss=loss+.15*F.smooth_l1_loss(v,cost)
                # Contrast offered actions only. We do not assign the price
                # of a censored rollout to a feasible action.
                known=(offer<255)
                z2=z.masked_fill(~known,-1.e4)
                if a.teacher in ('cost','shuffle'):
                    soft=(-(offer-price[:,None])*.75).masked_fill(~known,-1.e4).softmax(1)
                    loss=loss-.1*(soft*z2.log_softmax(1)).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            pick=z.argmax(1,keepdim=True)
            offered=z.masked_fill(offer==255,-1.e4).argmax(1,keepdim=True)
            chosen=offer.gather(1,pick).squeeze(1)
            best=offer.gather(1,offered).squeeze(1)
            # Require every tied action to grow before labeling a state.
            growth=~((offer==price[:,None]).view(len(rows),-1,4)[:,:,:3]).flatten(1).any(1)
            counts.update(states=len(rows),correct=int((chosen==price).sum()),
                      recovered=int((chosen<255).sum()),offered=int((best==price).sum()),
                      regret=int((best-price).sum()),growth=int(growth.sum()),
                      uphill=int((growth&(chosen==price)).sum()),steps=1)
            losses+=float(loss.detach())*len(rows)
    check(counts['states'] and math.isfinite(losses),'no samples')
    return dict(**counts,loss=losses/counts['states'])


def run(a):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    ticks=time.process_time()
    tic=time.monotonic()
    check(0<a.epochs<=100 and 1<=a.batch<=256 and 0<a.lr<=.03,'training limits')
    a.out.mkdir(exist_ok=True,parents=True)
    db=Store(a.samples)
    net=Net(a.width,a.dim,a.mode,a.rounds)
    count=sum(p.numel() for p in net.parameters())
    cfg={k:v for k,v in vars(a).items() if k not in ('samples','out','stop')}
    cfg.update(network=faces.version(),training=code(),samples=db.key,parameters=count)
    sig=sha(raw(cfg))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.005,foreach=False)
    # All epoch shuffling is a function of the training seed and epoch.
    path=a.out/'resume.pt'
    history=[]
    best=None
    if path.exists():
        rec=torch.load(path,map_location='cpu',weights_only=True)
        check(rec['signature']==sig,'different run')
        net.load_state_dict(rec['model'])
        opt.load_state_dict(rec['optimizer'])
        torch.set_rng_state(rec['rng'])
        history=rec['history']
        best=rec['best']
        check(len(history)<=a.epochs,'epoch count')
        print('resume',len(history),best)
    else:
        normalize(net,db,a)
        save(a.out/'base.safetensors',net,dict(recipe=cfg,epoch=-1))
    print('run',sig,count,a.mode,a.teacher,round(time.process_time()-ticks,3),flush=True)
    for j in range(len(history),a.epochs):
        torch.manual_seed((a.seed+373*(j+1))%2147483647)
        for group in opt.param_groups:group['lr']=a.lr*(.15+.85*math.cos(.5*math.pi*j/a.epochs)**2)
        learn=epoch(net,opt,db,j,a,True)
        valid=epoch(net,opt,db,j,a,False)
        quality=(valid['correct'],-valid['regret'],-valid['loss'])
        if best is None or quality>best[0]:
            best=(quality,j)
            for name in ('best','int8'):
                save(a.out/(name+'.safetensors'),net,dict(recipe=cfg,epoch=j),name=='int8')
        row=dict(epoch=j,train=learn,valid=valid,cpu=time.process_time()-ticks,wall=time.monotonic()-tic,
                 gpu_seconds=0,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        history.append(row)
        checkpoint(path,dict(signature=sig,model=net.state_dict(),optimizer=opt.state_dict(),
                             history=history,rng=torch.get_rng_state(),best=best))
        write(a.out/'log.json',dict(recipe=cfg,history=history,best=best))
        print('epoch',j,'train',learn['correct'],learn['states'],round(learn['loss'],4),
              'valid',valid,'cpu',round(row['cpu'],3),'wall',round(row['wall'],3),'rss',row['peak_kib'],flush=True)
        tic=time.monotonic()
        ticks=time.process_time()
        if a.stop and j+1>=a.stop:break
    if len(history)==a.epochs:
        # Check the serving artifacts against the exact examples of the
        # selected epoch. The serialized state contains a training recipe.
        tests={}
        for name in ('base','best','int8'):
            restored,meta=faces.load(a.out/(name+'.safetensors'))
            check(meta['meta']['recipe']==cfg,'export drift')
            scores=epoch(restored,None,db,best[1],a,False)
            if name=='best':check(scores==history[best[1]]['valid'],'export validation')
            tests[name]=dict(scores=scores,sha=sha((a.out/(name+'.safetensors')).read_bytes()))
        out=dict(recipe=cfg,history=history,best=best,artifacts=tests,
                 test_cpu=time.process_time()-ticks,test_wall=time.monotonic()-tic)
        write(a.out/'log.json',out)
        print('final',best,{k:v['scores']['correct'] for k,v in tests.items()},
              sum(x['cpu'] for x in history),out['test_cpu'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('samples','out'):p.add_argument(k,type=Path)
    p.add_argument('--teacher',choices=['steps','cost','shuffle','all','first'],default='cost')
    p.add_argument('--mode',choices=['both','faces','features'],default='both')
    for key,value in dict(width=32,dim=12,rounds=1,epochs=12,seed=913,batch=96,lr=.003,stop=0).items():
        p.add_argument('--'+key,type=type(value),default=value)
    run(p.parse_args())
