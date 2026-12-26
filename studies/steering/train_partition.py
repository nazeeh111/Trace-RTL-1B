"""Self-supervision by mixing operations from an already separated fold.

All labels come from the hidden predicate. No transfer parent or variant
is accepted. Training ignores rows where both arms agree. Inference never
receives an arm, a label, the number of hidden rows or a bit assignment.
"""
from partition import (Separate,features,scores,CLASSICAL,truth,decode,torch,np,raw,code,
    save,restore,file_sha,check,sha,Path,write,document,source,time,F)
from apprentice import store_state
from collections import Counter,defaultdict
import hashlib
import argparse
import resource


def revision():return sha(Path(__file__).read_bytes()+code().encode())


def combine(a,b,seed):
    rng=np.random.default_rng(seed)
    n=len(a)
    w=min(a.shape[1],b.shape[1])
    def crop(x):
        i=rng.integers(x.shape[1]-w+1)
        return x[:,i:i+w].copy()
    x=crop(a)
    y=crop(b)
    # Some operations share their inputs and some operate on disjoint
    # words. Mix before wiring the common data inputs.
    choice=int(rng.integers(5))
    if choice==0:y=x[::-1].copy()
    elif choice==1:y=y[:,::-1].copy()
    elif choice==2:y=np.tile(y[rng.integers(n)],(n,1))
    elif choice==3:y[y>=2]+=2*(int(x.max())//2)
    if rng.random()<.5:
        offset=np.arange(n)^rng.integers(n)
        y=y[offset]
    keep=(x!=y).any(axis=1)
    if keep.sum()<4:return
    m=rng.random(n)<rng.uniform(.25,.75)
    if min(int((keep&m).sum()),int((keep&~m).sum()))<2:return
    target=m[:,None]==m[None,:]
    weight=keep[:,None]&keep[None,:]&~np.eye(n,dtype=bool)
    z=np.where(m[:,None],x,y)
    return z,target,weight


def bank(book,part,count,views):
    check(part in ('train','selection'),'bad fold')
    rows=book['parts'][part][:count]
    check(len(rows)==count and len({r['fingerprint'] for r in rows})==count,'split')
    pool=defaultdict(list)
    for i,r in enumerate(rows):
        if 3<=r['selectors']<=6:pool[r['selectors']].append((i,source(r).data))
    h=hashlib.sha256()
    n=0
    groups={}
    specs=Counter()
    for k,cluster in sorted(pool.items()):
        if len(cluster)<2:continue
        examples=[]
        for j,(key,a) in enumerate(cluster):
            for u in range(views):
                origin=int(sha(raw([rows[key]['hash'],u,9853]))[:12],16)
                chosen=(j+1+origin%(len(cluster)-1))%len(cluster)
                idx,b=cluster[chosen]
                item=combine(a,b,origin)
                specs['attempted']+=1
                if item is None:continue
                z,y,w=item
                if part=='train' and u>0 and (z==z[0]).all():continue
                h.update(raw([key,u,idx]))
                x=features(z)
                for t in [x,y,w]:h.update(t.tobytes())
                examples.append((x,y,w))
                specs['directed_pairs']+=int(w.sum())
        if examples:
            groups[k]=tuple(torch.from_numpy(np.stack(v)) for v in zip(*examples,strict=True))
            n+=len(examples)
    check(n>0,'empty partition')
    return groups,dict(part=part,parents=count,views=views,examples=n,digest=h.hexdigest(),**specs)


def batches(groups,batch,rng):
    book=[]
    for k,(x,_,_) in groups.items():
        ids=rng.permutation(len(x))
        cap=min(batch,max(1,16384//(1<<(2*k))))
        for i in range(0,len(x),cap):book.append((k,ids[i:i+cap]))
    rng.shuffle(book)
    for k,ids in book:yield tuple(t[ids] for t in groups[k])


@torch.no_grad()
def assess(net,groups):
    stats=Counter()
    out=[]
    for k,(x,y,w) in groups.items():
        for i in range(len(x)):
            s=scores(net,x[i].numpy())
            p=decode(s)
            hit=(p[:,None]==p[None,:])==y[i].numpy()
            take=w[i].numpy()
            exact=int(hit[take].all())
            stats.update(cases=1,perfect=exact,pairs=int(take.sum()),correct=int(hit[take].sum()),
                         sum_accuracy=float(hit[take].mean()))
            out.append(truth(p))
    return dict(stats,mean=stats['sum_accuracy']/stats['cases']),out


def run(a):
    start=time.process_time()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    book=document(a.book)
    a.out.mkdir(parents=True,exist_ok=True)
    fit,spec=bank(book,'train',a.count,a.views)
    dev,trial=bank(book,'selection',a.val,2)
    net=Separate(a.width,a.depth,a.ablation)
    cfg=dict(version=revision(),model=net.cfg,seed=a.seed,rate=a.rate,batch=a.batch,epochs=a.epochs,
             train=spec,selection=trial,params=sum(p.numel() for p in net.parameters()),
             shuffle=a.shuffle,corpus=sha(raw(book)))
    print('config',cfg,'CPU',time.process_time()-start,flush=True)
    if a.shuffle:
        for k,(x,y,w) in fit.items():
            order=torch.randperm(len(x))
            fit[k]=(x,y[order],w[order])
    opt=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.02)
    state=a.out/'resume.pt'
    initial=a.out/'initial.safetensors'
    selected=a.out/'best.safetensors'
    curve=[]
    elapsed=previous=0
    if state.is_file():
        r=torch.load(state,map_location='cpu',weights_only=True)
        check(r['config']==cfg and r['best']==file_sha(selected) and r['initial']==file_sha(initial),
              'checkpoint changed')
        net.load_state_dict(r['model'])
        opt.load_state_dict(r['opt'])
        curve=r['curve']
        previous=r['previous']
        elapsed=r['elapsed']
    else:save(net,initial,dict(config=cfg,epoch=0))
    best=max((r['dev']['mean'] for r in curve),default=-1)
    for e in range(len(curve)+1,a.epochs+1):
        t=time.process_time()
        n=0
        loss=0.
        net.train()
        for x,y,w in batches(fit,a.batch,np.random.default_rng(a.seed+e)):
            opt.zero_grad(set_to_none=True)
            z=net(x)
            b=F.binary_cross_entropy_with_logits(z,y.float(),reduction='none')
            value=((b*w).sum((1,2))/w.sum((1,2))).mean()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss+=float(value.detach())*len(x)
            n+=len(x)
        check(n==spec['examples'],'missing examples')
        val=assess(net.eval(),dev)[0]
        if val['mean']>best:
            best=val['mean']
            save(net,selected,dict(config=cfg,epoch=e))
        curve.append(dict(epoch=e,loss=loss/n,dev=val,duration=time.process_time()-t))
        store_state(state,dict(config=cfg,model=net.state_dict(),opt=opt.state_dict(),curve=curve,
             best=file_sha(selected),initial=file_sha(initial),elapsed=elapsed+time.process_time()-start,
             previous=previous+time.monotonic()-wall))
        print(e,val['perfect'],round(val['mean'],5),round(loss/n,5),round(time.process_time()-t,3),
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        if a.until==e:return
    save(net,a.out/'final.safetensors',dict(config=cfg,epoch=a.epochs))
    model,info=restore(selected)
    save(model,a.out/'int8.safetensors',info['training'],True)
    stats={}
    results={}
    hashes={}
    for key in (*CLASSICAL,'initial','best','final','int8'):
        path=a.out/(key+'.safetensors')
        if key in CLASSICAL:net=key
        else:
            net,_=restore(path)
            hashes[key]=file_sha(path)
        stats[key],results[key]=assess(net,dev)
        print(key,stats[key]['perfect'],stats[key]['cases'],round(stats[key]['mean'],4),flush=True)
    check(stats['best']['mean']==best,'export changed')
    write(a.out/'predictions.json.gz',results)
    write(a.out/'report.json',dict(config=cfg,curve=curve,chosen=info['training']['epoch'],performance=stats,
           hashes=hashes,cpu=elapsed+time.process_time()-start,wall=previous+time.monotonic()-wall,
           gpu_seconds=0,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    for k,v in dict(count=896,val=140,views=2,batch=32,epochs=9,width=20,depth=2,seed=1567,
                   rate=.0025,until=0).items():p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--ablation',choices=('all','address','context','triangle'),default='all')
    p.add_argument('--shuffle',action='store_true')
    run(p.parse_args())
