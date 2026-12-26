"""Train a cofactor search policy from scratch on synthetic root windows.

Compare the teacher with witness-only training on the same examples.
On interrupted rows the teacher supplies no labels. Both methods can use
the pre-existing valid source witness on those rows. Evaluation measures
only completed minimum-length targets and always reports their coverage.
"""
from racer import code as model_code,Network,save,restore,features,torch,sha,check,np,Path
from exhaust import code as teacher,unpack,read,identity,actions,batches
from package import sha as file_sha
from collections import Counter,defaultdict
from torch.nn import functional as F
import json
import random
import resource
import time
import argparse
import math
import sqlite3
import hashlib


def code():
    return sha(Path(__file__).read_bytes()+(model_code()+teacher()).encode())


def dataset(source,path,fold,length,priced):
    tasks=list(batches(source,1190,fold,length))
    check(len(tasks)>0 and (not length or len(tasks)==length),'task count')
    labels={}
    manifest=hashlib.sha256()
    if priced:
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
            rev,raw=db.execute('select * from meta').fetchone()
            cfg=json.loads(raw)
            check(rev==teacher() and cfg['stop']==1190 and cfg['limit']==7,'teacher configuration')
            manifest.update(raw.encode())
            for i in range(0,len(tasks),cfg['batch']):
                item=db.execute('select src,hash,buf from chunks where fold=? and i=?',(fold,i)).fetchone()
                check(item is not None,'finish the requested teacher prefix first')
                h,k,buf=item
                rows=tasks[i:i+cfg['batch']]
                check(h==sha(repr(rows).encode()) and k==sha(buf),'root cache')
                for tag,p,a,d,x,c,w in unpack(buf,rows):
                    if d>=0:labels[tag]=(d,c)
                manifest.update(k.encode())
    groups=defaultdict(list)
    parents=set()
    ids=set()
    counts=Counter()
    for tag,seed,kind,body in tasks:
        p,a=read(body)
        check(identity(p)==tag and tag not in ids and kind not in ('mix','blend'),'case')
        parents.add(seed)
        ids.add(tag)
        n=len(p.inputs)
        manifest.update(repr((tag,seed,kind,body)).encode())
        front=set(g for g in a.gates if g[1]<n)
        y=np.asarray([g in front for g in actions(n)],dtype=np.uint8)
        check(front and y.sum()==len(front),'source instruction')
        d=-1
        if tag in labels:
            d,c=labels[tag]
            if d>0:
                y+=(c<255).astype(np.uint8)*2+(c==c.min()).astype(np.uint8)*4
                counts['changed']+=int(not np.any((y&5)==5))
            counts['d%d'%d]+=1
        counts['states']+=1
        groups[n].append((p,y,d,min(7,len(a.gates))))
    meta=dict(sha=manifest.hexdigest(),counts=dict(counts),parents=len(parents),priced=priced)
    return groups,meta,parents,ids


def stream(groups,size,seed=None):
    order=[]
    rng=random.Random(seed)
    for n,g in sorted(groups.items()):
        idx=list(range(len(g)))
        if seed is not None:rng.shuffle(idx)
        for i in range(0,len(g),size):order.append((n,idx[i:i+size]))
    if seed is not None:rng.shuffle(order)
    for n,idx in order:
        p,y,d,w=zip(*(groups[n][i] for i in idx))
        yield torch.from_numpy(features(p)),torch.from_numpy(np.stack(y)),torch.tensor(d),torch.tensor(w)


def calibrate(net,groups,seed):
    count=0
    a=torch.zeros_like(net.mu,dtype=torch.float64)
    b=torch.zeros_like(a)
    for x,*_ in stream(groups,96,seed):
        q=x.reshape(-1,x.shape[-1]).double()
        a+=q.sum(0)
        b+=q.square().sum(0)
        count+=len(q)
        if count>=196608:break
    net.mu.copy_(a/count)
    net.sd.copy_((b/count-(a/count).square()).clamp_min(.0025).sqrt())
    return count


def objective(logp,y,spread):
    check(bool(y.any(1).all()),'empty choice')
    mass=-logp.masked_fill(~y,-torch.inf).logsumexp(1)
    z=y.sum(1)
    uniform=-(logp*y).sum(1)/z-z.float().log()
    return (1-spread)*mass+spread*uniform


def loss(net,x,y,d,w,a):
    z,length=net(x)
    logp=z.log_softmax(1)
    supplied=(y&1)>0
    if a.label=='witness':
        target=supplied
        duration=w
    else:
        bits={'cells':4,'short':2}[a.label]
        target=torch.where((d>0)[:,None],(y&bits)>0,supplied)
        duration=torch.where(d>=0,d,w)
    move=objective(logp,target,a.spread)
    if a.label=='cells' and a.soft:
        short=torch.where((d>0)[:,None],(y&2)>0,supplied)
        move=(1-a.soft)*move+a.soft*objective(logp,short,a.spread)
    l=F.cross_entropy(length,duration,reduction='none')
    return (move+a.length*l).mean(),dict(rows=len(x),policy=float(move.detach().sum()),
                duration=float(l.detach().sum()),actions=y.numel())


@torch.inference_mode()
def evaluate(net,data):
    net.eval()
    stats=Counter()
    for x,y,d,w in stream(data,96):
        z,length=net(x)
        check(torch.isfinite(z).all() and torch.isfinite(length).all(),'invalid score')
        picks=z.argsort(dim=1,descending=True,stable=True)[:,:4]
        stats.update(rows=len(x),actions=y.numel(),depth=int((d>=0).sum()),length=int((d==length.argmax(1)).sum()))
        for name,flag in (('witness',1),('short',2),('cells',4)):
            support=(y&flag)>0
            valid=support.any(1)
            top=support.gather(1,picks)
            stats[name]+=int(valid.sum())
            stats[name+'_one']+=int(top[:,0].sum())
            stats[name+'_four']+=int(top.any(1).sum())
            stats[name+'_nll']-=float(z.log_softmax(1).masked_fill(~support,-torch.inf).logsumexp(1)[valid].sum())
        for k in range(1,8):
            stats['d%d'%k]+=int((d==k).sum())
            stats['d%d_hit'%k]+=int(((d==k)&top[:,0]).sum())
    return dict(stats)


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t=time.process_time()
    wall=time.monotonic()
    check(a.limit>=0 and 0<=a.spread<=1 and 0<=a.soft<=1 and a.epochs>0 and 1<=a.batch<=512,'flags')
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    fit,fm,fp,fi=dataset(a.source,a.roots,'fit',a.limit,a.label!='witness')
    dev,dm,dp,di=dataset(a.source,a.roots,'dev',3072,True)
    check(fp.isdisjoint(dp) and fi.isdisjoint(di),'split leakage')
    net=Network(a.width,a.mode)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.012)
    flags={k:v for k,v in vars(a).items() if k not in ('until','source','roots','out')}
    meta=dict(recipe=flags,version=code(),training=fm,dev=dm,torch=str(torch.__version__),
              parameters=sum(p.numel() for p in net.parameters()))
    state=out/'resume.pt'
    book=dict(history=[],best=None,cpu=0.,wall=0.,updates=0,peak_kib=0,gpu_seconds=0)
    if state.exists():
        raw=torch.load(state,weights_only=True,map_location='cpu')
        check(raw['meta']==meta,'configuration changed')
        net.load_state_dict(raw['net'])
        opt.load_state_dict(raw['opt'])
        book=raw['book']
        print('resumed',len(book['history']),book['updates'])
    else:
        book['calibrated']=calibrate(net,fit,a.seed)
        save(out/'initial.safetensors',net,dict(meta,epoch=0))
        book['initial']=evaluate(net,dev)
        print('initial',fm['counts'],meta['parameters'],book['initial']['cells_one'])
    base_cpu=book['cpu'];base_wall=book['wall']
    def tick():
        book.update(cpu=base_cpu+time.process_time()-t,wall=base_wall+time.monotonic()-wall,
            peak_kib=max(book['peak_kib'],resource.getrusage(0).ru_maxrss))
    for epoch in range(len(book['history']),a.epochs):
        net.train()
        stats=Counter()
        for x,y,d,w in stream(fit,a.batch,a.seed+epoch):
            step=(epoch+stats['rows']/fm['counts']['states'])/a.epochs
            rate=a.lr*(.12+.88*math.cos(math.pi*.5*step)**2)*min(1.,(book['updates']+1)/18)
            for g in opt.param_groups:g['lr']=rate
            opt.zero_grad(set_to_none=True)
            score,counts=loss(net,x,y,d,w,a)
            score.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            book['updates']+=1
            stats.update(counts)
        check(stats['rows']==fm['counts']['states'],'incomplete epoch')
        result=evaluate(net,dev)
        rank=(result['cells_one'],result['short_one'],-result['cells_nll'])
        if book['best'] is None or rank>book['best'][0]:
            book['best']=(rank,epoch+1)
            save(out/'best.safetensors',net,dict(meta,epoch=epoch+1))
        book['history'].append(dict(epoch=epoch+1,train=dict(stats),dev=result))
        tick()
        tmp=out/'resume.tmp'
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),book=book,meta=meta),tmp)
        tmp.replace(state)
        print('epoch',epoch+1,result['cells_one'],result['cells'],result['d5_hit'],result['d6_hit'],
              result['length'],round(book['cpu'],2),book['peak_kib'])
        if a.until==epoch+1:return
    save(out/'final.safetensors',net,dict(meta,epoch=a.epochs))
    best,info=restore(out/'best.safetensors')
    check(evaluate(best,dev)==book['history'][book['best'][1]-1]['dev'],'export mismatch')
    save(out/'int8.safetensors',best,info['meta'],True)
    quant,_=restore(out/'int8.safetensors')
    book['quantized']=evaluate(quant,dev)
    book['weights']={k.stem:file_sha(k) for k in sorted(out.glob('*.safetensors'))}
    tick()
    tmp=out/'report.tmp'
    tmp.write_text(json.dumps(dict(meta=meta,**book),sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(out/'report.json')
    print('selected',book['best'],book['quantized']['cells_one'],round(book['cpu'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','roots','out'):p.add_argument(field,type=Path)
    p.add_argument('--label',choices=['witness','short','cells'],default='cells')
    p.add_argument('--mode',choices=['all','local','point','joint','marginal'],default='all')
    for key,v in dict(seed=663,epochs=10,width=32,batch=96,limit=0,until=0,
                      lr=.003,spread=.22,soft=.12,length=.15).items():
        p.add_argument('--'+key,type=type(v),default=v)
    main(p.parse_args())
