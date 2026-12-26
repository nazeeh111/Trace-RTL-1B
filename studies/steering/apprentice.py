"""Distill dynamic-program continuations into a permutation-equivariant policy."""
import argparse
from collections import defaultdict,Counter
import hashlib
import random
import resource
import time
from chooser import Choice,save,restore,torch,F,sha,fingerprint,file_sha
from oracle import revision,lookup,db_open,examples,plain,actions,check,Path,np,read,raw
from factors import normalized
from tablegen import write


def identify():
    return sha(Path(__file__).read_bytes()+(revision()+fingerprint()).encode())


def data(db,book,part,limit,scramble=0):
    digest=hashlib.sha256()
    rng=np.random.default_rng(scramble)
    groups=defaultdict(list)
    kept=0
    tokens=0
    for rec in book['parts'][part][:limit]:
        entry=lookup(db,rec)
        check(entry is not None,'label missing '+rec['hash'])
        digest.update(rec['hash'].encode()+entry[0]+entry[1])
        for j,(x,y) in enumerate(examples(entry)):
            n=round(float(x[0,56])*9)
            lift=j==0
            check(len(x)==len(actions(n) if lift else plain(n)) and n>=2,'width')
            if scramble:y=y[rng.permutation(len(y))]
            groups[n,lift].append(np.column_stack((x,y)))
            tokens+=len(x)
        kept+=1
    bank={}
    for key in sorted(groups):
        x=np.stack(groups.pop(key))
        bank[key]=(torch.from_numpy(normalized(x[:,:,:-1])),torch.from_numpy(x[:,:,-1].copy()))
    return bank,dict(digest=digest.hexdigest(),cases=kept,tokens=tokens,states=sum(len(x) for x,y in bank.values()))


def batch(bank,size,seed=None):
    indices=[]
    rng=random.Random(seed)
    for k,(x,y) in bank.items():
        order=list(range(len(x)))
        if seed is not None:rng.shuffle(order)
        for j in range(0,len(x),size):
            indices.append((k,torch.tensor(order[j:j+size],dtype=torch.long)))
    if seed is not None:rng.shuffle(indices)
    for k,idx in indices:
        x,y=bank[k]
        yield k,x.index_select(0,idx),y.index_select(0,idx)


def loss(a,b,y):
    # Soft listwise target handles tied optima. Calibrate future cost on
    # every option, including low probability and dominated moves.
    goal=torch.log1p(y)
    distribution=F.softmax(-14*goal,-1)
    kl=F.kl_div(F.log_softmax(a,-1),distribution,reduction='batchmean')
    value=F.smooth_l1_loss(b,goal,beta=.15)
    return kl+value*.35


@torch.inference_mode()
def evaluate(net,bank):
    net.eval()
    stats=Counter()
    for (n,lift),x,y in batch(bank,128):
        scores,b=net(x,n,lift)
        lo=y.min(1).values
        idx=scores.argmax(1,keepdim=True)
        chosen=y.gather(1,idx)[:,0]
        count=len(x)
        check(torch.isfinite(scores).all() and torch.isfinite(b).all(),'nonfinite network')
        stats['total']+=count
        stats['hits']+=int((lo==chosen).sum())
        stats['loss']+=float(loss(scores,b,y))*count
        if lift:
            stats['roots']+=count
            stats['root_hits']+=int((lo==chosen).sum())
            stats['best']+=float(lo.sum())
            stats['chosen']+=float(chosen.sum())
            stats['regret']+=float(((chosen-lo)/(lo+1)).sum())
    stats['regret']/=stats['roots']
    stats['loss']/=stats['total']
    return dict(stats)


def rank(metrics):
    return metrics['regret'],metrics['loss'],-metrics['root_hits']


def store_state(path,record):
    tmp=path.with_suffix('.saving')
    torch.save(record,tmp)
    tmp.replace(path)


def run(a):
    start=time.monotonic()
    begin=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    book=read(a.book)
    db=db_open(a.db,book)
    net=Choice(a.width,a.rounds,a.mask)
    train,fit=data(db,book,'train',a.count,a.seed if a.shuffle else 0)
    dev,val=data(db,book,'selection',a.val)
    db.close()
    meta=dict(version=identify(),network=net.cfg,weights=sum(p.numel() for p in net.parameters()),
        train=fit,selection=val,book=sha(raw(book)),seed=a.seed,rate=a.rate,epochs=a.epochs,
        shuffle=a.shuffle,batch=a.batch)
    check(fit['cases']>0 and val['cases']>0 and 1<=a.epochs<=200 and a.batch>0,'size')
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/'resume.pt'
    opt=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,.12*a.rate)
    names={n:a.out/(n+'.safetensors') for n in ['initial','best','final','int8']}
    if checkpoint.exists():
        snapshot=torch.load(checkpoint,map_location='cpu',weights_only=True)
        check(snapshot['metadata']==meta,'resume configuration mismatch')
        net.load_state_dict(snapshot['tensors'])
        scheduler.load_state_dict(snapshot['schedule'])
        opt.load_state_dict(snapshot['optimizer'])
        record=snapshot['record']
        check(file_sha(names['initial'])==record['initial'],'initial mismatch')
        # Regenerate the best file in case of a crash between atomic writes.
        best=snapshot['best']
        current=Choice(**net.cfg)
        current.load_state_dict(best)
        k=record['epoch']
        check(save(current,names['best'],dict(plan=meta,epoch=k))==record['best'],'best mismatch')
    else:
        init=evaluate(net,dev)
        record=dict(metrics=[init],epoch=0,seconds=0.,wall=0.,updates=0,metadata=meta)
        record['initial']=save(net,names['initial'],dict(plan=meta,epoch=0))
        record['best']=save(net,names['best'],dict(plan=meta,epoch=0))
        best={k:v.clone() for k,v in net.state_dict().items()}
    print('train',meta['weights'],fit['cases'],fit['states'],fit['tokens'],val['cases'],len(record['metrics'])-1)
    last=record['seconds']
    wall=record['wall']
    for epoch in range(len(record['metrics']),1+min(a.epochs,a.until or a.epochs)):
        net.train()
        load=time.process_time()
        losses=0.
        for (n,lift),x,y in batch(train,a.batch,a.seed+epoch):
            opt.zero_grad(set_to_none=True)
            v=loss(*net(x,n,lift),y)
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses+=float(v.detach())*len(x)
            record['updates']+=1
        scheduler.step()
        elapsed=time.process_time()-load
        val_metrics=evaluate(net,dev)
        val_metrics['train_loss']=losses/fit['states']
        val_metrics['train_cpu']=elapsed
        val_metrics['actions_per_cpu_second']=fit['tokens']/elapsed
        if rank(val_metrics)<rank(record['metrics'][record['epoch']]):
            record['best']=save(net,names['best'],dict(plan=meta,epoch=epoch))
            record['epoch']=epoch
            best={k:v.clone() for k,v in net.state_dict().items()}
        record['metrics'].append(val_metrics)
        record.update(seconds=time.process_time()-begin+last,wall=time.monotonic()-start+wall,
                      peak_kib=max(record.get('peak_kib',0),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        store_state(checkpoint,dict(record=record,metadata=meta,tensors=net.state_dict(),optimizer=opt.state_dict(),
                                     best=best,schedule=scheduler.state_dict()))
        print(epoch,val_metrics['root_hits'],val_metrics['hits'],round(val_metrics['regret'],5),
              round(elapsed,3),round(record['seconds'],3),record['peak_kib'],flush=True)
    if len(record['metrics'])<=a.epochs:return
    record['final']=save(net,names['final'],dict(plan=meta,epoch=a.epochs))
    model,info=restore(names['best'])
    record['int8']=save(model,names['int8'],info['training'],True)
    q,_=restore(names['int8'])
    record['quantized']=evaluate(q,dev)
    write(a.out/'report.json',record)
    print('best',record['epoch'],record['best'],round(record['quantized']['regret'],5))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['book','db','out']:p.add_argument(key,type=Path)
    p.add_argument('--shuffle',action='store_true')
    p.add_argument('--mask',action='store_true')
    for k,v in dict(seed=1289,rate=.002,width=48,rounds=2,count=1392,val=140,epochs=18,batch=96,until=0).items():
        p.add_argument('--'+k,default=v,type=type(v))
    run(p.parse_args())
