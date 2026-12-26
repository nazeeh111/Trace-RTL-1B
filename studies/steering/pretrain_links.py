"""Learn inverse synthesis by hiding a construction inside training tables.

Sample a shared substitution of input wires. Render original and substituted
words, mask some of the partners, reorder all modes, and discard the opcode,
variable names and earlier control assignment. Predict the hidden partners
and bypasses. This is a pretext task. Only remapping can measure its value.
"""
from link_policy import (Table,Path,np,torch,F,Alignment,observe,save,restore,file_sha,
                         code as model_code,sha,raw,check,initial)
from tablegen import restore as source,read,write
from apprentice import store_state
from collections import Counter,defaultdict
import hashlib
import argparse
import time
import resource
import random
import math


def revision():return sha(Path(__file__).read_bytes()+model_code().encode())


def generate(r,idx):
    rng=np.random.default_rng(int(sha(('hidden-links-v1/'+r['hash']+'/'+str(idx)).encode())[:16],16))
    t=source(r)
    a=initial(t).data
    if len(a)<2:return
    n=t.inputs
    move=2*np.arange(n+1)
    pool=np.arange(1,n+1)
    option=idx%6
    if option==0:
        move[1:]=2*rng.permutation(pool)
    elif option==1:
        move[1:]=2*np.roll(pool,rng.integers(1,n+1))
    elif option==2:
        change=rng.choice(pool,size=max(1,n//2),replace=False)
        move[change]=2*rng.permutation(change)
    elif option==3:
        move[1:]=2*rng.integers(0,n+1,n)+rng.integers(0,2,n)
    elif option==4:
        move[1:]=2*pool[::-1]
        move[1:]^=rng.integers(0,2,n)
    else:
        jump=rng.integers(1,n+1)*rng.choice([-1,1])
        move[1:]=2*np.where((pool+jump>0)&(pool+jump<=n),pool+jump,0)
    count=min(len(a),int(rng.choice([4,6,8,12,16])))
    order=rng.permutation(len(a))[:count]
    perm=rng.permutation(t.width)
    taken=set()
    keep=[]
    who=[]
    ratio=rng.choice([0.,0.,.125,.25,.4])
    for j in order:
        row=a[j,perm]
        other=(move[row>>1]^(row&1)).astype(np.int32)
        seq=[row,other]
        if rng.random()<ratio:seq=[seq[rng.integers(2)]]
        for cand in seq:
            sig=cand.tobytes()
            if sig not in taken:
                taken.add(sig)
                keep.append(cand)
                who.append(j)
    if len(keep)<4:return
    mix=rng.permutation(len(keep))
    matrix=np.stack(keep)[mix]
    labels=np.asarray(who)[mix]
    present=labels[:,None]==labels[None,:]
    np.fill_diagonal(present,present.sum(1)==1)
    check((present.sum(1)==1).all() and np.array_equal(present,present.T),'ambiguous match')
    target=present.argmax(1)
    if (target==np.arange(len(target))).all():return
    return matrix,target


def fingerprint(data):
    # Ignores row, bit and wire permutations and whole-wire polarity.
    q=data>>1
    span=np.sort(np.sum(q[:,None]==q[None,:],axis=-1),axis=1)
    counts=np.bincount(q.ravel())
    return sha(raw([sorted(span.tolist()),sorted(counts[counts>0].tolist()),
                    sorted((q==0).sum(1).tolist())]))


def examples(book,part,n,reps,seen,shuffle):
    digest=hashlib.sha256()
    groups=defaultdict(list)
    counts=Counter()
    parents=set()
    for r in book['parts'][part][:n]:
        for view in range(reps):
            counts.update(requested=1)
            result=generate(r,view)
            if result is None:
                counts.update(trivial=1)
                continue
            words,target=result
            mark=fingerprint(words)
            if mark in seen:
                counts.update(duplicates=1)
                continue
            seen.add(mark)
            parents.add(r['hash'])
            if shuffle:
                rng=np.random.default_rng(int(mark[:16],16))
                p=rng.permutation(len(target))
                target=np.argsort(p)[target[p]]
            digest.update(raw([r['hash'],view,mark,target.tolist()]))
            groups[len(words)].append((observe(words),target))
            counts.update(tasks=1,rows=len(words),bypass=int((target==np.arange(len(words))).sum()))
    counts.update(parents=len(parents))
    data={n:(torch.from_numpy(np.stack([x for x,y in rows])),
             torch.from_numpy(np.stack([y for x,y in rows]))) for n,rows in groups.items()}
    return data,dict(identity=digest.hexdigest(),counts=dict(counts))


def batches(groups,batch,seed=None):
    rng=random.Random(seed)
    batches=[]
    for n in sorted(groups):
        x,y=groups[n]
        order=list(range(len(x)))
        if seed is not None:rng.shuffle(order)
        stride=min(batch,max(1,4096//(n*n)))
        for j in range(0,len(order),stride):batches.append((n,order[j:j+stride]))
    if seed is not None:rng.shuffle(batches)
    for n,ids in batches:
        x,y=groups[n]
        yield x[ids],y[ids]


@torch.no_grad()
def validate(net,data,batch=64):
    if not isinstance(net,str):net.eval()
    stats=Counter()
    for x,target in batches(data,batch):
        b,n,_=target.shape+(1,)
        if net=='distance':score=x[:,:,:,4]-torch.eye(n)
        elif net=='reuse':score=x[:,:,:,4]+x[:,:,:,11]+x[:,:,:,22]-2*x[:,:,:,10]-4*torch.eye(n)
        else:score=net(x)
        check(torch.isfinite(score).all(),'prediction')
        valid=score.argmax(-1)==target
        bypass=target==torch.arange(n)
        stats.update(tasks=b,rows=b*n,correct=int(valid.sum()),bypass=int(bypass.sum()),
                     by_ok=int((valid&bypass).sum()),complete=int(valid.all(1).sum()),
                     nll=float(F.cross_entropy(score.flatten(0,1),target.flatten(),reduction='sum')))
    stats['accuracy']=stats['correct']/stats['rows']
    stats['per_link']=(stats['correct']-stats['by_ok'])/(stats['rows']-stats['bypass'])
    return dict(stats)


def train(a):
    start=time.process_time()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    book=read(a.book)
    seen=set()
    dev,dev_meta=examples(book,'selection',a.val,a.views,seen,False)
    fit,fit_meta=examples(book,'train',a.count,a.views,seen,a.shuffle)
    model=Alignment(a.width,a.rounds,a.blind)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.rate,weight_decay=.009)
    spec=dict(model=model.cfg,parameters=sum(p.numel() for p in model.parameters()),seed=a.seed,
              train=fit_meta,dev=dev_meta,version=revision(),rate=a.rate,batch=a.batch,epochs=a.epochs,
              shuffle=a.shuffle,count=a.count,val=a.val,views=a.views,book=sha(raw(book)))
    print('loaded',spec['parameters'],fit_meta['counts'],dev_meta['counts'],time.process_time()-start)
    a.out.mkdir(exist_ok=True,parents=True)
    cp=a.out/'resume.pt'
    file=lambda name:a.out/(name+'.safetensors')
    cost=prior=0
    if cp.is_file():
        ck=torch.load(cp,weights_only=True,map_location='cpu')
        report=ck['report']
        check(report['spec']==spec,'changed training')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        cost=report['cpu']
        prior=report['wall']
    else:
        report=dict(spec=spec,metrics=[],index=-1,gpu_seconds=0,peak_kib=0,
                 initial=save(model,file('initial'),dict(spec=spec,epoch=0)),
                 references={ref:validate(ref,dev) for ref in ('distance','reuse')})
    def mark():
        report.update(cpu=cost+time.process_time()-start,wall=prior+time.monotonic()-wall,
                      peak_kib=max(report['peak_kib'],resource.getrusage(0).ru_maxrss))
    for epoch in range(len(report['metrics']),a.epochs+1):
        seen=loss_sum=0
        if epoch:
            model.train()
            for group in optimizer.param_groups:
                group['lr']=a.rate*(.11+.89*math.cos(.5*math.pi*(epoch-1)/a.epochs)**2)
            for x,y in batches(fit,a.batch,a.seed+epoch):
                optimizer.zero_grad(set_to_none=True)
                value=model(x)
                loss=F.cross_entropy(value.flatten(0,1),y.flatten())
                check(torch.isfinite(loss),'training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                loss_sum+=float(loss.detach())*y.numel()
                seen+=y.numel()
        metrics=validate(model,dev,a.batch)
        if report['index']<0 or metrics['nll']<report['metrics'][report['index']]['dev']['nll']:
            report.update(index=epoch,best=save(model,file('best'),dict(spec=spec,epoch=epoch)))
        mark()
        report['metrics'].append(dict(epoch=epoch,train=loss_sum/max(1,seen),dev=metrics,cpu=report['cpu']))
        store_state(cp,dict(report=report,model=model.state_dict(),optimizer=optimizer.state_dict()))
        print(epoch,metrics['complete'],round(metrics['accuracy'],6),round(metrics['per_link'],6),
              round(metrics['nll']/metrics['rows'],5),round(report['cpu'],3),report['peak_kib'],flush=True)
        if epoch and epoch==a.until:return
    report['final']=save(model,file('final'),dict(spec=spec,epoch=a.epochs))
    best,info=restore(file('best'))
    check(report['best']==file_sha(file('best')) and info['training']['epoch']==report['index'],'checkpoint')
    report['int8']=save(best,file('int8'),info['training'],True)
    net,info=restore(file('int8'))
    report['quantized']=validate(net,dev,1)
    mark()
    write(a.out/'report.json',report)
    print('verified',report['index'],report['quantized'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    for k in ('shuffle','blind'):p.add_argument('--'+k,action='store_true')
    for k,d in dict(width=32,rounds=2,views=6,count=840,val=96,seed=245,batch=32,rate=.002,
                    epochs=12,until=0).items():p.add_argument('--'+k,type=type(d),default=d)
    train(p.parse_args())
