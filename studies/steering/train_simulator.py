"""Fit a model of implementation outcomes from measured control programs.

Train by parent. A repeated realized graph contributes total weight one,
divided equally among its programs. Label permutation is within parent.
"""
from simulator import (Simulator,save,restore,risk,array,code,states,torch,F,np,
                       Path,check,sha)
from sequence_data import read,fetch,open_sequence,raw,Counter
from tablegen import write
from apprentice import store_state
import random
import math
import time
import resource
import hashlib
import argparse


def revision():return sha(Path(__file__).read_bytes()+code().encode())


def records(book,db,part,limit,shuffle=False):
    source=book['parts'][part][:limit]
    counts=Counter()
    digest=hashlib.sha256()
    result=[]
    for rec in source:
        item=fetch(db,rec)
        check(item,'absent '+part+' item '+str(len(result)))
        digest.update(raw(item))
        rows=item['rows']
        occurrences=Counter(q['graph'] for q in rows)
        keys=sorted(occurrences)
        order=keys.copy()
        if shuffle:random.Random('shuffle-payoff-v1/'+rec['hash']).shuffle(order)
        inputs={q['graph']:q['mapped'][:2] for q in rows}
        target={k:inputs[v] for k,v in zip(keys,order,strict=True)}
        truth=np.asarray([target[v['graph']] for v in rows],np.float32)
        topology=np.asarray([q['features'] for q in rows],np.float32)
        x=array([states(r) for r in rows])
        weight=np.array([1/occurrences[q['graph']] for q in rows],np.float32)
        result.append((x,topology,truth,weight))
        counts.update(parents=1,programs=len(rows),graphs=len(occurrences),
                      timing_miss=int((truth[:,1]<0).sum()),moves=sum(len(q['plan']) for q in rows))
    return result,dict(identity=digest.hexdigest(),counts=dict(counts))


def stack(rows,batch,seed=None):
    ids=list(range(len(rows)))
    if seed is not None:random.Random(seed).shuffle(ids)
    for start in range(0,len(ids),batch):
        subset=ids[start:start+batch]
        data=[rows[i] for i in subset]
        xs,topology,truth,weight=map(np.concatenate,zip(*data,strict=True))
        lengths=[len(q[0]) for q in data]
        groups=np.repeat(np.arange(len(data)),lengths)
        j=np.arange(len(groups))-np.repeat(np.cumsum([0]+lengths[:-1]),lengths)
        yield subset,tuple(torch.from_numpy(x) for x in [xs,topology,truth,weight,groups,j]),max(lengths)


def group(a,where,width,default=0):
    g,j=where
    n=int(g[-1])+1
    z=torch.full((n,width),float(default),dtype=a.dtype)
    return z.index_put((g,j),a)


def loss(net,data,n,contrast):
    x,graph,truth,w,*index=data
    a,s=net(x,graph)
    desired=torch.log1p(truth[:,0])
    slack=truth[:,1]
    fit=F.smooth_l1_loss(a,desired,reduction='none',beta=.12)
    fit+=.3*F.smooth_l1_loss(s,slack,reduction='none',beta=.16)
    weights=group(w,index,n)
    regression=(group(w*fit,index,n).sum(1)/weights.sum(1)).mean()
    if not contrast:return regression
    # A valid completion always has priority over a late one. Include
    # all branches in the distribution and preserve their multiplicities.
    measured=desired+torch.relu(-slack)+3*(slack<0)
    pred=group(risk(a,s),index,n,50)
    target=group(measured,index,n,50)
    logs=weights.clamp_min(1e-12).log()
    student=F.log_softmax(-pred*10+logs,1)
    teacher=F.softmax(-target*10+logs,1)
    pair=F.kl_div(student,teacher,reduction='batchmean')
    return regression+pair*contrast


@torch.no_grad()
def validate(net,rows,batch=12,save_rows=False):
    if net is not None:net.eval()
    metrics=Counter()
    records=[]
    for ids,data,n in stack(rows,batch):
        x,g,t,w,i,j=data
        if net is None:
            a=torch.log1p(.266*x[:,:,0].sum(1))
            s=torch.ones_like(a)
        else:a,s=net(x,g)
        check(torch.isfinite(a).all() and torch.isfinite(s).all(),'non-finite prediction')
        metrics.update(programs=len(x),weight=float(w.sum()),absolute=float(((a-torch.log1p(t[:,0])).abs()*w).sum()),
                       delay=float(((s-t[:,1]).abs()*w).sum()),late=int((t[:,1]<0).sum()),
                       detected=int(((s<0)&(t[:,1]<0)).sum()),false_alarm=int(((s<0)&(t[:,1]>=0)).sum()))
        predicted=risk(a,s)
        for q,idx in enumerate(ids):
            select=i==q
            r=predicted[select]
            target=t[select]
            feasible=target[:,1]>=0
            area=target[:,0]
            priority=area.masked_fill(~feasible,1e9)
            chosen=int(r.argmin())
            if save_rows:
                records.append(dict(index=idx,choice=chosen,log_area=a[select].tolist(),slack=s[select].tolist()))
            metrics['cases']+=1
            if not feasible.any():
                metrics['unavailable']+=1
                continue
            oracle=priority.min()
            if feasible[chosen]:
                regret=float(area[chosen]/oracle-1)
                metrics.update(optimal=int(priority[chosen]==oracle))
            else:
                metrics['rejected']+=1
                regret=1.
            metrics.update(regret=regret)
            actual=area.log()+3*(~feasible)
            pair=(actual[:,None]-actual[None,:])>1e-5
            agreement=((r[:,None]-r[None,:])>0)
            metrics.update(pairs=int(pair.sum()),concordant=int((agreement&pair).sum()))
    check(len(rows)==metrics['cases'],'coverage')
    metrics.update(mean_regret=metrics['regret']/metrics['cases'],accuracy=metrics['concordant']/max(1,metrics['pairs']),
                   mae=metrics['absolute']/metrics['weight'],timing_mae=metrics['delay']/metrics['weight'])
    return dict(metrics),records


def train(a):
    start=time.process_time()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    book=read(a.book)
    db,info=open_sequence(a.db,book)
    train,train_meta=records(book,db,'train',a.count,a.shuffle)
    dev,dev_meta=records(book,db,'selection',a.val)
    db.close()
    net=Simulator(a.width,a.rounds,a.structure,not a.blind)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.005)
    spec=dict(model=net.cfg,parameters=sum(v.numel() for v in net.parameters()),teacher=info,
              train=train_meta,dev=dev_meta,version=revision(),seed=a.seed,epochs=a.epochs,
              rate=a.rate,batch=a.batch,contrast=a.contrast,shuffle=a.shuffle)
    cp=a.out/'resume.pt'
    a.out.mkdir(exist_ok=True,parents=True)
    file=lambda k:a.out/(k+'.safetensors')
    offset=prior=0.
    if cp.is_file():
        saved=torch.load(cp,weights_only=True,map_location='cpu')
        check(spec==saved['config'],'resume configuration')
        net.load_state_dict(saved['net'])
        optimizer.load_state_dict(saved['opt'])
        report=saved['report']
        best=saved['best']
        offset=report['cpu']
        prior=report['wall']
    else:
        report=dict(config=spec,initial=save(net,file('initial'),dict(spec=spec,epoch=0)),
                    price=validate(None,dev)[0],metrics=[],peak_kib=0,gpu_seconds=0,index=0)
        best=None
    print('setup',spec['parameters'],train_meta['counts'],dev_meta['counts'],report['price']['mean_regret'],flush=True)
    for epoch in range(len(report['metrics']),min(a.epochs,a.until or a.epochs)+1):
        if epoch:
            for p in optimizer.param_groups:p['lr']=a.rate*(.15+.85*math.cos(math.pi*(epoch-1)/a.epochs*.5)**2)
        net.train()
        total=0.
        if epoch:
            for keys,data,n in stack(train,a.batch,a.seed+epoch):
                optimizer.zero_grad(set_to_none=True)
                value=loss(net,data,n,a.contrast)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total+=float(value.detach())*len(keys)
        stats,_=validate(net,dev)
        stats['loss']=total/len(train)
        score=stats['mean_regret']+stats['mae']*.25+.05*stats['timing_mae']
        stats['selection']=score
        if best is None or score<report['metrics'][report['index']]['selection']:
            best={k:v.clone() for k,v in net.state_dict().items()}
            report.update(index=epoch,best=save(net,file('best'),dict(spec=spec,epoch=epoch)))
        report['metrics'].append(stats)
        report.update(cpu=time.process_time()-start+offset,wall=time.monotonic()-wall+prior,
                      peak_kib=max(report['peak_kib'],resource.getrusage(0).ru_maxrss))
        store_state(cp,dict(config=spec,net=net.state_dict(),opt=optimizer.state_dict(),report=report,best=best))
        print(epoch,stats['optimal'],round(stats['mae'],5),round(stats['timing_mae'],5),
              round(stats['mean_regret'],5),round(stats['accuracy'],4),round(report['cpu'],3),
              report['peak_kib'],flush=True)
    if len(report['metrics'])<=a.epochs:return
    report['final']=save(net,file('final'),dict(spec=spec,epoch=a.epochs))
    winner,info=restore(file('best'))
    report['int8']=save(winner,file('int8'),info['training'],True)
    report['quantized'],q=validate(restore(file('int8'))[0],dev,1,True)
    report['selected'],f=validate(winner,dev,1,True)
    write(a.out/'predictions.json.gz',dict(quantized=q,full=f))
    report.update(total_cpu=time.process_time()-start+offset,total_wall=time.monotonic()-wall+prior)
    write(a.out/'report.json',report)
    print('verified',report['index'],report['best'],report['quantized'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['book','db','out']:p.add_argument(k,type=Path)
    for flag in ['structure','blind','shuffle']:p.add_argument('--'+flag,action='store_true')
    for k,v in dict(count=840,val=140,seed=431,width=48,rounds=2,epochs=24,contrast=.18,
                    until=0,batch=16,rate=.0018).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
