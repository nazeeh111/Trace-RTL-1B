"""Search distillation for arbitrary controlled permutations.

Train the same product-cube network with either full completion prices,
immediate switch prices, prices omitting the inverse decoder, or shuffled
outcomes. The validation teacher remains fixed in all comparisons.
"""
from transport import (np,torch,F,Transport,observe,block,check,assign,simulate,code,
                       sha,raw,Path,save,restore,file_sha,math)
from tablegen import read,write,restore as source
from swap_search import settings,fetch
from feedback import database
from apprentice import store_state
from collections import Counter,defaultdict
from itertools import islice
import argparse
import hashlib
import random
import time
import resource


def revision():return sha(Path(__file__).read_bytes()+code().encode())


def mask_scores(items,kind,rng):
    cost=np.asarray([z['costs'] for z in items],np.float32)
    if kind=='layer':return cost[:,6]+cost[:,5]
    if kind=='free':return cost[:,4]-3*cost[:,5]
    if kind=='full':return cost[:,4]
    if kind=='shuffled':
        order=list(range(len(cost)))
        rng.shuffle(order)
        return cost[order,4]
    raise ValueError('price')


def study(book,db,part,count,teacher):
    groups=defaultdict(list)
    digest=hashlib.sha256()
    stats=Counter()
    for r in book['parts'][part][:count]:
        item=fetch(db,r)
        check(item,'missing '+part+' measurements')
        t=source(r)
        check(len(item['search'])==t.selectors,'pivot coverage')
        digest.update(raw([r,item['search']]))
        context=observe(t.data)
        for j,q in enumerate(item['search']):
            entries=q['records']
            scores=mask_scores(entries,teacher,random.Random(r['hash']+'/'+str(j)))
            m=len(t.data)//2
            best=int(scores.argmin())
            discount=max(0.,1.-float(scores[best])/max(float(scores[0]),1.))
            perm=np.array([e['perm'] for e in entries],np.int16)
            check((perm[0]==np.arange(m)).all() and
                  np.all(np.sort(perm,axis=1)==np.arange(m)[None,:]),'permutations')
            z=block(t,context,j)
            f=q['fixed']
            if part=='selection':
                check(best==q['index'],'teacher order')
                data=(t,j,f)
            else:data=None
            groups[m].append((z,perm,scores,best,discount,data))
            stats.update(circuits=1,trials=len(perm),links=m,changes=int(best!=0),past=int(best>=f))
        stats.update(parents=1)
    check(stats['parents']==count,'missing data')
    return groups,dict(identity=digest.hexdigest(),counts=dict(stats))


def batches(groups,cap,seed=None):
    rng=random.Random(seed)
    todo=[]
    for m,group in sorted(groups.items()):
        size=min(cap,max(1,4096//(m*m)))
        ids=list(range(len(group)))
        if seed is not None:rng.shuffle(ids)
        for j in range(0,len(ids),size):
            todo.append((m,ids[j:j+size]))
    if seed is not None:rng.shuffle(todo)
    for m,idx in todo:
        rows=[groups[m][i] for i in idx]
        features=torch.from_numpy(np.stack([x[0] for x in rows]))
        perms=torch.from_numpy(np.stack([x[1] for x in rows])).long()
        scores=torch.from_numpy(np.stack([x[2] for x in rows]))
        gain=torch.tensor([x[4] for x in rows],dtype=torch.float32)
        opt=torch.tensor([x[3] for x in rows])
        yield features,perms,scores,gain,opt,[x[-1] for x in rows]


def loss(z,perms,prices,improvement,opt,rank):
    b,m,_=z.shape
    anchor=perms[torch.arange(b),opt]
    nll=F.cross_entropy(z.reshape(-1,m),anchor.reshape(-1),reduction='none').view(b,m)
    changed=anchor!=torch.arange(m)[None]
    weight=(1+changed.float()*2)
    order=(weight*nll).sum(1)/weight.sum(1)
    # Scores are centered by both endpoints. A full matching always
    # consumes each origin and destination once.
    energy=z.gather(2,perms.transpose(1,2)).sum(1)/math.sqrt(m)
    dist=prices/prices.min(1).values.clamp_min(1)[:,None]
    target=(-20*dist).softmax(1)
    contrast=F.kl_div(F.log_softmax(energy,1),target,reduction='none').sum(1)
    scale=.18+(improvement*10).clamp_max(1)
    return ((order+contrast*rank)*scale).sum()/scale.sum()


@torch.no_grad()
def validate(net,groups,cap=32):
    net.eval()
    stat=Counter()
    results=[]
    for x,perms,price,gain,best,other in batches(groups,cap):
        logits=net(x)
        check(torch.isfinite(logits).all(),'bad logits')
        for z,p,q,i,(t,j,f) in zip(logits.numpy(),perms.numpy(),price.numpy(),best.tolist(),other,strict=True):
            perm=assign(z)
            c=simulate(t,j,[perm])[0]
            same=np.all(p==perm,1)
            v=int(c[4])
            initial=int(q[0])
            teacher=int(q[i])
            fixed=int(q[:f].min())
            if same.any():check(int(q[same.argmax()])==v,'replay changed')
            stat.update(cases=1,initial=initial,teacher=teacher,fixed=fixed,total=v,retain=min(v,initial),
                        plus=min(v,fixed),improve=int(v<initial),worse=int(v>initial),novel=int(not same.any()),
                        beats_fixed=int(v<fixed),record=int(v<teacher),solved=int(v<=teacher),
                        hit=int((perm==p[i]).sum()),size=len(p[i]),original=int(v==initial))
            results.append([t.digest(),j,perm.tolist(),c.tolist(),initial,fixed,teacher,int(not same.any())])
    stat['score']=(stat['retain']+.25*stat['total']+.75*stat['plus'])/max(1,stat['initial'])
    return dict(stat),results


def train(a):
    start=time.process_time()
    tick=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    book=read(a.book)
    ledger=settings(book,a.search_seed,a.trials)
    db=database(a.db,ledger)
    fit,learn=study(book,db,'train',a.count,a.teacher)
    dev,test=study(book,db,'selection',a.val,'full')
    db.close()
    net=Transport(a.width,a.layers,a.mode)
    learner=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.009)
    spec=dict(ledger=ledger,model=net.cfg,parameters=sum(p.numel() for p in net.parameters()),
              version=revision(),train=learn,dev=test,seed=a.seed,rank=a.rank,epochs=a.epochs,
              batch=a.batch,rate=a.rate,teacher=a.teacher)
    a.out.mkdir(exist_ok=True,parents=True)
    checkpoint=a.out/'resume.pt'
    file=lambda name:a.out/(name+'.safetensors')
    cost=clock=0
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        report=state['report']
        check(report['spec']==spec,'resume mismatch')
        net.load_state_dict(state['net'])
        learner.load_state_dict(state['opt'])
        cost=report['cpu']
        clock=report['wall']
    else:
        report=dict(spec=spec,metrics=[],index=-1,peak_kib=0,gpu_seconds=0,
                    initial=save(net,file('initial'),dict(spec=spec,epoch=0)))
    print('setup',spec['parameters'],learn['counts'],test['counts'],time.process_time()-start)
    for epoch in range(len(report['metrics']),a.epochs+1):
        total=seen=0
        if epoch:
            net.train()
            for params in learner.param_groups:
                params['lr']=a.rate*(.12+.88*math.cos(.5*math.pi*(epoch-1)/a.epochs)**2)
            for x,p,y,g,b,_ in batches(fit,a.batch,a.seed+epoch):
                learner.zero_grad(set_to_none=True)
                objective=loss(net(x),p,y,g,b,a.rank)
                check(torch.isfinite(objective),'nonfinite objective')
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                learner.step()
                total+=len(p)*float(objective.detach())
                seen+=len(p)
        metrics,_=validate(net,dev)
        if report['index']<0 or metrics['score']<report['metrics'][report['index']]['dev']['score']:
            report.update(index=epoch,best=save(net,file('best'),dict(spec=spec,epoch=epoch)))
        report.update(cpu=cost+time.process_time()-start,wall=clock+time.monotonic()-tick,
                      peak_kib=max(resource.getrusage(0).ru_maxrss,report['peak_kib']))
        report['metrics'].append(dict(epoch=epoch,loss=total/max(1,seen),dev=metrics))
        store_state(checkpoint,dict(net=net.state_dict(),opt=learner.state_dict(),report=report))
        print(epoch,metrics['improve'],metrics['worse'],metrics['novel'],metrics['beats_fixed'],
              metrics['record'],round(metrics['score'],6),round(report['cpu'],3),report['peak_kib'],flush=True)
        if epoch and epoch==a.until:return
    report['final']=save(net,file('final'),dict(spec=spec,epoch=a.epochs))
    best,meta=restore(file('best'))
    check(report['best']==file_sha(file('best')) and meta['training']['epoch']==report['index'],'bad export')
    report['int8']=save(best,file('int8'),meta['training'],True)
    selected,info=restore(file('int8'))
    report['quantized'],records=validate(selected,dev,1)
    report.update(total_cpu=cost+time.process_time()-start,total_wall=clock+time.monotonic()-tick)
    write(a.out/'report.json',report)
    write(a.out/'validation.json.gz',dict(records=records,sha=report['int8']))
    print('verified',report['index'],report['quantized'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','out'):p.add_argument(k,type=Path)
    for k,d in dict(search_seed=725,trials=96,width=24,layers=1,seed=257,epochs=12,rate=.0025,
                    batch=32,count=384,val=140,rank=.12,until=0).items():
        p.add_argument('--'+k.replace('_','-'),type=type(d),default=d)
    p.add_argument('--teacher',choices=['full','layer','shuffled','free'],default='full')
    p.add_argument('--mode',choices=['full','signal','blind'],default='full')
    train(p.parse_args())
