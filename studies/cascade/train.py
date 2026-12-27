"""Train a joint code-writing policy with and without cost feedback."""
from negotiation import (Policy,Batch,save,restore,softmax,code as model,add,torch,F,nn,
                         inflate,long,sha,raw,ints,np,require,Counter,Path)
from encode import spec,connect,verify,load,unpack
import random,math,time,resource,json,sys,argparse,os


def code():return sha(Path(__file__).read_bytes()+model().encode())


def data(a):
    book=load(a.book)
    db=connect(a.data)
    verify(db,spec(book))
    groups=[]
    marks=[]
    for part,limit in (('train',a.limit),('selection',a.valid)):
        out=[]
        wanted=book['parts'][part][:limit]
        receipt=db.execute("select idx,parent,report,arrays from sample where fold=? and idx<? order by idx",
                          (part,limit))
        for i,parent,rec,arr in receipt:
            require(parent==wanted[i]['digest'],'wrong training split')
            marks.append([part,i,parent,sha(rec),sha(arr) if arr else None])
            if not arr:continue
            item=unpack(arr)
            item['parent']=parent
            item['family']=wanted[i]['family']
            out.append(item)
        require(len(marks)==sum(len(book['parts'][k][:n]) for k,n in
                 [('train',a.limit)]+([('selection',a.valid)] if part!='train' else [])),
                 'complete data before training')
        groups.append(out)
    require(min(map(len,groups))>=4,'too few parents')
    db.close()
    return *groups,sha(raw(marks))


def batches(items,epoch,a,training):
    rows=list(items)
    if training:random.Random(531*a.seed+epoch).shuffle(rows)
    batch=[]
    size=0
    for r in rows:
        n=len(r['local'])
        if batch and (size+n>a.arcs or len(batch)>=a.batch):
            yield batch
            batch=[];size=0
        batch.append(r)
        size+=n
    if batch:yield batch


def signal(b,items,mode):
    active=[]
    target=[]
    for r in items:
        f=inflate(r)
        if mode=='imitation':
            ids=r['dp']
            good=r['first_prices0'][ids,0]>=0
        else:
            ids=r['last0']
            good=r['live0']>0
        y=np.zeros(f.m,np.float32)
        y[ids[good]]=1./max(1,good.sum())
        if mode=='shuffled':
            rng=np.random.default_rng(int(r['parent'][:12],16))
            for i in np.where(good)[0]:
                start,end=f.cols[i:i+2]
                y[start:end]=rng.permutation(y[start:end])
        target.append(y)
    return torch.from_numpy(np.concatenate(target))/len(items)


def objective(b,trace,items,mode):
    losses=[]
    ref=None if mode=='demand' else signal(b,items,mode)
    for z,p,fee in trace:
        if mode=='demand':loss=fee
        else:
            prob=softmax(z,b.parent,b.n)
            target=-(ref*prob.clamp_min(1.e-12).log()).sum()
            loss=target+.65*fee if mode=='joint' else target
        losses.append(loss)
    return .7*losses[-1]+.3*torch.stack(losses).mean()


def assess(rows,chosen,counts):
    for r in rows:
        f=inflate(r)
        pick=chosen[:f.n]
        chosen=chosen[f.n:]-f.m
        # Only the proposed program is evaluated here. No search response is
        # given to the model when assessing generalization.
        p=np.zeros(f.m)
        p[pick]=1.
        cost,alive,slope=f.demand(p)
        def bill(key):
            p.fill(0.)
            p[r[key]]=1.
            return int(f.demand(p)[0])
        anchor=bill('dp')
        best=bill('last0')
        counts.update(n=1,base=anchor,local=best,model=int(cost),strict=min(anchor,int(cost)),
                      wins=int(cost<anchor),losses=int(cost>anchor),beats=int(cost<best),
                      loses=int(cost>best),gain=1.-cost/anchor,
                      use=int(sum(alive)),diff=int((pick!=r['dp'])[alive>0].sum()))
    require(len(chosen)==0,'batch split')


def epoch(net,opt,samples,j,a,training):
    net.train(training)
    stats=Counter()
    loss_sum=0.
    temp=max(.55,1.-.6*j/a.epochs) if training else 1.
    for rows in batches(samples,j,a,training):
        b=Batch(rows)
        if training:opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            trace=net(b,temp)
            loss=objective(b,trace,rows,a.loss)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        z=trace[-1][0].detach()
        require(bool(torch.isfinite(z).all()),'numerics')
        assess(rows,b.decision(z),stats)
        stats.update(choices=b.m,nodes=b.n)
        loss_sum+=float(loss.detach())*len(rows)
    require(math.isfinite(loss_sum),'nonfinite loss')
    return dict(stats,loss=loss_sum/len(samples),mean=stats['gain']/stats['n'])


def write(path,content):
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(raw(content))
    tmp.replace(path)


def report(stats):
    return [stats[k] for k in ('base','local','model','wins','losses','beats','loses')]


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tic=time.process_time()
    wall=time.monotonic()
    fit,val,stamp=data(a)
    net=Policy(a.width,a.depth,a.mode,not a.no_prior)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('out','book','data','stop')}
    cfg.update(version=code(),examples=stamp,parameters=sum(v.numel() for v in net.parameters()),
               trained=len(fit),validation=len(val))
    identity=sha(raw(cfg))
    print('data',identity,cfg['parameters'],a.loss,a.mode,len(fit),len(val),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    file=a.out/'resume.pt'
    scores=a.out/'scores.json'
    logs=[]
    best=None
    if file.exists():
        d=torch.load(file,map_location='cpu',weights_only=True)
        require(d['identity']==identity,'changed study')
        net.load_state_dict(d['net'])
        opt.load_state_dict(d['opt'])
        logs,best=d['logs'],d['best']
    else:
        save(net,a.out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for j in range(len(logs),a.epochs):
        for group in opt.param_groups:group['lr']=.00025+.00175*math.cos(math.pi*j/(2*a.epochs))**2
        batch=epoch(net,opt,fit,j,a,True)
        test=epoch(net,None,val,j,a,False)
        key=(test['model'],-test['mean'])
        if best is None or key<best[0]:
            best=(key,j)
            for label in ('best','int8'):
                save(net,a.out/(label+'.safetensors'),dict(cfg=cfg,epoch=j),label=='int8')
        entry=dict(train=batch,valid=test,cpu=time.process_time()-tic,wall=time.monotonic()-wall,
                   peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
        logs.append(entry)
        tmp=file.with_suffix('.tmp')
        torch.save(dict(identity=identity,net=net.state_dict(),opt=opt.state_dict(),logs=logs,best=best),tmp)
        tmp.replace(file)
        write(scores,dict(cfg=cfg,logs=logs,best=best))
        print('epoch',j,round(batch['loss'],4),report(test),round(test['mean']*100,3),
              round(entry['cpu'],3),entry['peak_kib'],flush=True)
        tic=time.process_time()
        wall=time.monotonic()
        if a.stop and j+1>=a.stop:break
    if len(logs)==a.epochs:
        checkpoints={}
        for s in ('initial','best','int8'):
            p=a.out/(s+'.safetensors')
            actor,meta=restore(p)
            require(meta['meta']['cfg']==cfg,'validation mismatch')
            res=epoch(actor,None,val,best[1],a,False)
            if s=='best':require(res==logs[best[1]]['valid'],'export changed')
            checkpoints[s]=dict(result=res,sha256=sha(p.read_bytes()))
        write(scores,dict(cfg=cfg,logs=logs,best=best,checkpoints=checkpoints,
                          audit_cpu=time.process_time()-tic,audit_wall=time.monotonic()-wall))
        print('done',best,{k:report(v['result']) for k,v in checkpoints.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    for k,v in dict(seed=389,limit=1511,valid=138,batch=16,arcs=16000,width=40,
                    depth=3,epochs=20,stop=0).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--mode',choices=['joint','local'],default='joint')
    p.add_argument('--loss',choices=['demand','joint','imitation','shuffled','intervention'],default='joint')
    p.add_argument('--no-prior',action='store_true')
    a=p.parse_args()
    require(1<=a.batch<=256 and 1<=a.epochs<=100 and 4<=a.limit<=1511 and 4<=a.valid<=138,'size')
    train(a)

