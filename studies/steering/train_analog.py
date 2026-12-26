"""Pretrain a relation network on generated steering tables with holes."""
from analog import (Analog,torch,F,np,raw,code,save,restore,file_sha,blindfold,rank,check,
                    sha,Path,write,document,source,time,random,K,DIM)
from apprentice import store_state
import argparse
import hashlib
import resource


def revision():
    return sha(Path(__file__).read_bytes()+code().encode())


def bank(book,part,count,views,take):
    rows=book['parts'][part][:count]
    check(part in ('train','selection') and len(rows)==count,'split')
    digest=hashlib.sha256()
    sizes=[]
    items=[]
    for row in rows:
        t=source(row)
        n=0
        for i in range(views):
            seed=int(sha(raw([row,i,231]))[:12],16)
            x,live,y=blindfold(t,seed,take)
            check((~y|live).all() and live[:,0].all(),'invalid candidates')
            for a in (x,live,y):digest.update(a.tobytes())
            items.append((x,live,y))
            n+=len(x)
        sizes.append(n)
    x,live,y=map(np.concatenate,zip(*items,strict=True))
    labels=np.where(y.any(-1),np.argmax(y,axis=1),-1)
    stats=dict(parents=count,views=views,take=take,hash=digest.hexdigest(),examples=len(x),
               covered=int((labels>=0).sum()),split=part)
    return (x,live,labels,np.repeat(np.arange(count),sizes)),stats


def assess(net,info):
    x,live,y,p=info
    s=rank(net,x,live)
    choice=s.argmax(axis=1)
    success=(choice==y).astype(float)
    average=np.bincount(p,success)/np.bincount(p)
    order=np.argsort(-s,axis=1)
    return dict(hit=int(success.sum()),cases=len(y),top3=int((order[:,:3]==y[:,None]).sum()),
                covered=int((y>=0).sum()),accuracy=float(success.mean()),
                mean=float(average.mean()),perfect=int((average==1).sum())),choice.tolist()


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start=time.process_time()
    wall=time.monotonic()
    begin=start
    a.out.mkdir(exist_ok=True,parents=True)
    book=document(a.book)
    data,source_cfg=bank(book,'train',a.count,a.views,a.take)
    dev,spec=bank(book,'selection',a.val,2,a.take)
    net=Analog(a.width,a.depth,a.ablation)
    parameters=sum(p.numel() for p in net.parameters())
    cfg=dict(parameters=parameters,model=net.cfg,seed=a.seed,rate=a.rate,batch=a.batch,
             epochs=a.epochs,shuffle=a.shuffle,train=source_cfg,dev=spec,
             code=revision(),corpus=sha(raw(book)))
    print('config',cfg,'CPU',time.process_time()-start,flush=True)
    train_x,live,labels,p=[torch.from_numpy(v) for v in data]
    if a.shuffle:
        # Randomly reassign valid target positions within each width.
        for n in range(1,K+1):
            idx=torch.nonzero((live.sum(1)==n)&(labels>=0)).flatten()
            labels[idx]=labels[idx[torch.randperm(len(idx))]]
    options=torch.nonzero((labels>=0)&(live.sum(1)>1)).flatten()
    opt=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.01)
    state=a.out/'resume.pt'
    initial=a.out/'initial.safetensors'
    selected=a.out/'best.safetensors'
    curve=[]
    elapsed=previous=0
    if state.exists():
        record=torch.load(state,map_location='cpu',weights_only=True)
        check(record['config']==cfg and file_sha(initial)==record['initial'],'resume config')
        net.load_state_dict(record['network'])
        opt.load_state_dict(record['optimizer'])
        curve=record['curve']
        elapsed=record['elapsed']
        previous=record['previous']
        torch.set_rng_state(record['rng'])
        if file_sha(selected)!=record['hash']:
            temp=Analog(a.width,a.depth,a.ablation)
            temp.load_state_dict(record['best'])
            save(temp,selected,dict(spec=cfg,epoch=record['epoch']))
            torch.set_rng_state(record['rng'])
        best=record['best']
    else:save(net,initial,dict(spec=cfg,epoch=0))
    for epoch in range(len(curve)+1,a.epochs+1):
        t=time.process_time()
        order=options[torch.randperm(len(options))]
        net.train()
        total=0
        for idx in order.split(a.batch):
            value=net(train_x[idx],live[idx])
            loss=F.cross_entropy(value,labels[idx])
            check(torch.isfinite(loss),'loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            total+=float(loss.detach())*len(idx)
        val=assess(net.eval(),dev)[0]
        score=val['mean']
        if not curve or score>max(q['dev']['mean'] for q in curve):
            save(net,selected,dict(spec=cfg,epoch=epoch))
            best={k:v.detach().clone() for k,v in net.state_dict().items()}
            best_at=epoch
        else:
            best_at=max(range(len(curve)),key=lambda i:curve[i]['dev']['mean'])+1
        seconds=time.process_time()-t
        curve.append(dict(epoch=epoch,dev=val,nll=total/len(order),cpu=seconds,examples=len(order)))
        store_state(state,dict(config=cfg,network=net.state_dict(),optimizer=opt.state_dict(),best=best,
                    epoch=best_at,curve=curve,initial=file_sha(initial),hash=file_sha(selected),
                    rng=torch.get_rng_state(),elapsed=elapsed+time.process_time()-begin,
                    previous=previous+time.monotonic()-wall))
        print(epoch,val['hit'],val['perfect'],round(score,5),round(total/len(order),5),
              round(seconds,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        if epoch==a.until:return
    last=a.out/'final.safetensors'
    save(net,last,dict(spec=cfg,epoch=a.epochs))
    winner,meta=restore(selected)
    good=meta['training']['epoch']
    save(winner,a.out/'int8.safetensors',meta['training'],True)
    stats={}
    decoded={}
    for method in ('first','plurality','column','distance','translation','cube','strong',
                   'initial','best','final','int8'):
        path=a.out/(method+'.safetensors')
        model=restore(path)[0] if path.is_file() else method
        stats[method],decoded[method]=assess(model,dev)
        print(method,stats[method]['hit'],stats[method]['mean'],flush=True)
    check(stats['best']==curve[good-1]['dev'],'export changed')
    hashes={k:file_sha(a.out/(k+'.safetensors')) for k in ('initial','best','final','int8')}
    write(a.out/'predictions.json.gz',decoded)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    write(a.out/'report.json',dict(config=cfg,curve=curve,chosen=good,performance=stats,hashes=hashes,
          cpu=elapsed+time.process_time()-begin,wall=previous+time.monotonic()-wall,
          gpu_seconds=0,peak_kib=usage.ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    for k,d in dict(count=840,val=140,views=2,take=36,width=20,depth=1,epochs=10,
                    rate=.003,seed=391,batch=384,until=0).items():
        p.add_argument('--'+k,type=type(d),default=d)
    p.add_argument('--shuffle',action='store_true')
    p.add_argument('--ablation',choices=('all','local','counts'),default='all')
    train(p.parse_args())

