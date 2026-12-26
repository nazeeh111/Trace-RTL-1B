"""Continue the sparse operand Transformer on exhaustively priced suffixes.

Every active FFN is trained and evaluated in isolation. The router, attention,
shared edge projections and layer norms remain frozen. Only a complete set of
checksummed stripes can be exported. A pilot prefix of the data, expert slice,
or missing update precludes a model release.
"""
from curriculum import (INDEX,FORGE,HERE,STRIPE,code as dataset,sha,file_sha,check,
                        PURE,weights,decode,WITNESS,SHORTEST,XOR,CELLS)
from switch_model import (parameters,snapshot,compress,expand,part_name,
                          signature,Policy,KIND)
from package import store
from collections import Counter,defaultdict
from pathlib import Path
import torch
import numpy as np
import sqlite3
import argparse
import hashlib
import time
import random
import math
import resource
import shutil
import json


BASE=FORGE/'weights/wide-scratch-327.safetensors'
LABELS=dict(witness=WITNESS,short=SHORTEST,xor=XOR,cells=CELLS)


def fingerprint():
    return sha(Path(__file__).read_bytes()+signature().encode()+dataset().encode())


def write(path,record):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def identity(db,limit,index):
    raw,cfg=db.execute('select * from settings').fetchone()
    info=json.loads(cfg)
    check(dataset()==raw and file_sha(index)==info['index'],'target identity')
    splits={}
    for fold in ('dev','fit'):
        if fold=='fit' and limit:
            query='select i,src,stats from jobs where fold=? and source=0 and i<? order by i'
            rows=db.execute(query,(fold,limit)).fetchall()
            boundary=db.execute("select 1 from jobs where fold='fit' and source=0 and i=?",(limit,)).fetchone()
            end=db.execute("select summary from splits where fold='fit'").fetchone()
            check([j for j,h,s in rows]==list(range(0,limit,info['batch'])) and
                  (boundary or end and json.loads(end[0])['tasks']==limit),'training prefix incomplete')
            splits[fold]=sha(repr(rows).encode())
        else:
            record=db.execute('select digest from splits where fold=?',(fold,)).fetchone()
            check(bool(record),'missing split '+fold)
            splits[fold]=record[0]
    return info,splits


def records(db,fold,stripe,limit):
    query='select source,i,digest,buf from blocks where fold=? and stripe=? order by source,i'
    for origin,i,tag,block in db.execute(query,(fold,stripe)):
        if limit and fold=='fit' and (origin or i>=limit):break
        check(sha(block)==tag,'block checksum')
        yield from decode(block)


def group(rows,ids,dev,witness_only,novisit):
    wanted=set(ids)
    groups=defaultdict(list)
    for row in rows:
        r,n,x,y,c,src,d,t=row
        if r not in wanted:continue
        if not dev and src==2 and (witness_only or novisit or d<0):continue
        # Copy small arrays whose backing buffers span entire chunks.
        groups[r].append((n,x,y.copy(),c.copy(),src,d,t))
    return groups


def batches(rows,cap,rng=None):
    # Near-homogeneous shapes limit padding and activation memory.
    by_n=defaultdict(list)
    for row in rows:by_n[row[0]].append(row)
    parts=[]
    for n,samples in sorted(by_n.items()):
        if rng:rng.shuffle(samples)
        for i in range(0,len(samples),cap):
            parts.append((n,samples[i:i+cap]))
    if rng:rng.shuffle(parts)
    chunks=[];chunk=[];used=0
    for n,part in parts:
        if chunk and used+len(part)>cap:
            chunks.append((used,chunk))
            chunk=[];used=0
        chunk.append((n,part))
        used+=len(part)
    if chunk:chunks.append((used,chunk))
    return chunks


def tensors(rows):
    features=np.stack([r[1] for r in rows])
    x=torch.zeros((*features.shape[:2],53))
    x[:,:,PURE]=torch.from_numpy(features).float()
    y=torch.from_numpy(np.stack([r[2] for r in rows]))
    c=torch.from_numpy(np.stack([r[3] for r in rows]))
    s=torch.tensor([r[4] for r in rows])
    d=torch.tensor([r[5] for r in rows])
    t=torch.tensor([r[6] for r in rows])
    return x,y,c,s,d,t


def choices(y,d,kind):
    if kind=='witness':return (y&WITNESS)>0
    return torch.where((d>=2)[:,None],(y&LABELS[kind])>0,(y&WITNESS)>0)


def objective(logits,correct,coverage):
    check(bool(correct.any(1).all()),'missing action')
    p=logits.log_softmax(1)
    mass=-p.masked_fill(~correct,-torch.inf).logsumexp(1)
    k=correct.sum(1)
    spread=-(p*correct).sum(1)/k-k.float().log()
    return (1-coverage)*mass+coverage*spread


def loss(logits,y,c,s,d,t,cfg):
    target=choices(y,d,cfg.label)
    primary=objective(logits,target,cfg.coverage)
    # A feasible but expensive continuation is ordered ahead of one
    # that has no completion within the shortest achievable length.
    if cfg.soft and cfg.label=='cells':
        short=choices(y,d,'short')
        primary=(1-cfg.soft)*primary+cfg.soft*objective(logits,short,cfg.coverage)
    # Focus on the first few decisions and increase the relative frequency
    # of supervised short completions. The constants are tunable controls.
    weight=torch.where(d>=2,cfg.exact,1.)*torch.where(t==0,cfg.root,1.)
    with torch.no_grad():
        hit=target.gather(1,logits.argmax(1,keepdim=True))
        row=Counter(examples=len(s),hits=int(hit.sum()),exact=int((d>=2).sum()),
                    loss=float(primary.sum()),weight=float(weight.sum()))
    return (primary*weight).sum(),row


@torch.no_grad()
def measure(logits,y,c,s,d,t):
    check(bool(torch.isfinite(logits).all()),'nonfinite score')
    order=logits.argsort(dim=1,descending=True,stable=True)[:,:4]
    counts=Counter(states=len(s))
    for key,flag in LABELS.items():
        supported=(y&flag)>0
        valid=supported.any(1)
        if not valid.any():continue
        found=supported.gather(1,order)
        counts[key]=int(valid.sum())
        counts[key+'_hit']=int(found[:,0].sum())
        counts[key+'_four']=int(found.any(1).sum())
        nll=-logits[valid].log_softmax(1).masked_fill(~supported[valid],-torch.inf).logsumexp(1)
        counts[key+'_nll']=float(nll.sum())
        if key=='cells':
            cost=c.int().gather(1,order[:,0:1])[:,0]
            best=c.int().amin(1)
            usable=cost<255
            counts['price_excess']=int((cost[usable]-best[usable]).sum())
            counts['priced']=int(usable.sum())
            for name,mask in [('visit',s==2),('root',t==0),('retained',s==1),
                              ('teacher',s==0),('deep',d==3)]:
                counts[name]=int((mask&valid).sum())
                counts[name+'_hit']=int((mask&found[:,0]).sum())
    return counts


@torch.no_grad()
def assess(net,dev,cap):
    stats=Counter()
    for _,chunk in batches(dev,cap):
        for n,part in chunk:
            x,*targets=tensors(part)
            stats.update(measure(net(x,n),*targets))
    return stats


@torch.no_grad()
def install(net,contents):
    for k,t in parameters(net).items():t.copy_(contents[k])


def adapt(a,r,train,dev,policy):
    net=policy.net
    initial=policy.expert(r)
    install(net,initial)
    meta=dict(index=r,rows=len(train),before=dict(assess(net,dev,a.batch)),epochs=[])
    if not train:
        check(a.trial,'empty expert')
        meta.update(after=meta['before'],steps=0,changed=0,error=0.)
        return None,meta
    optimizer=torch.optim.AdamW(list(parameters(net).values()),lr=a.lr,weight_decay=0.,foreach=False)
    steps=0
    for epoch in range(a.epochs):
        rng=random.Random(a.seed+100003*r+epoch)
        for g in optimizer.param_groups:g['lr']=a.lr*(.28+.72*math.cos(.5*math.pi*epoch/a.epochs)**2)
        stats=Counter()
        for total,block in batches(train,a.batch,rng):
            optimizer.zero_grad(set_to_none=True)
            for n,part in block:
                x,*targets=tensors(part)
                score,row=loss(net(x,n),*targets,a)
                (score/total).backward()
                stats.update(row)
                stats.update(literals=2*n*len(part),actions=len(part)*x.size(1))
            norm=torch.nn.utils.clip_grad_norm_(list(parameters(net).values()),1.,error_if_nonfinite=True)
            optimizer.step();steps+=1
            stats.update(steps=1,grad_norm=float(norm))
        check(stats['examples']==len(train),'training count')
        meta['epochs'].append(dict(stats))
    current=snapshot(net)
    encoded=compress(current,policy.base)
    exported=expand(encoded,policy.base)
    changed=sum(int((t!=initial[k]).sum()) for k,t in exported.items())
    mse=sum(float((t-current[k]).square().sum()) for k,t in exported.items())/sum(q.numel() for q in exported.values())
    check(changed>0 and steps>0 and math.isfinite(mse),'no learning')
    install(net,exported)
    meta.update(after=dict(assess(net,dev,a.batch)),steps=steps,changed=changed,error=math.sqrt(mse))
    return encoded,meta


def collect(parts):
    before=Counter();after=Counter();stats=Counter()
    for q in parts:
        for meta in q['experts']:
            before.update(meta['before'])
            after.update(meta['after'])
            for row in meta['epochs']:stats.update(row)
            stats.update(trained=int(meta['steps']>0),changed=meta['changed'],rows=meta['rows'])
        stats.update(cpu=q['cpu'],wall=q['wall'])
    return dict(before=dict(before),after=dict(after),total=dict(stats))


def finish(a,cfg,routing):
    all_parts=[]
    shards=[]
    for i in range(len(a.meta['shards'])):
        path=a.out/f'log-{i:04d}.json'
        book=json.loads(path.read_text())
        check(book['config']==cfg and book['lo']==i*STRIPE and book['hi']==(i+1)*STRIPE,'stripe report')
        check([r['index'] for r in book['experts']]==list(range(book['lo'],book['hi'])),'expert coverage')
        info={k:book[k] for k in ['lo','hi','sha']}
        part=a.out/'policy'/part_name(i)
        check(file_sha(part)==book['sha'],'stripe bytes')
        note,payload=weights(part)
        check(note==dict(config=cfg,kind=KIND,lo=book['lo'],hi=book['hi']),'stripe metadata')
        check(all(len(t)==STRIPE for t in payload.values()),'incomplete pack')
        shards.append(info)
        all_parts.append(book)
    summary=collect(all_parts)
    check(summary['total']['trained']==a.meta['parameters']['experts'],'untrained slot')
    index=dict(kind=KIND,base=a.meta['base'],code=signature(),parameters=a.meta['parameters'],
               config=cfg,shards=shards)
    tag=store(a.out/'policy.safetensors',{'routing':routing},index)
    report=dict(index=tag,config=cfg,parameters=a.meta['parameters'],shards=shards,summary=summary)
    write(a.out/'report.json',report)
    print('index',tag,summary['total'])


def run(a):
    start=time.process_time();begin=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    db=sqlite3.connect(f'file:{a.data}?mode=ro',uri=True,timeout=60)
    internal,splits=identity(db,a.limit,a.index)
    a.meta,tensors=weights(a.index)
    k=a.meta['parameters']['experts']
    check(len(a.meta['shards'])*STRIPE==k==internal['experts'],'routing layout')
    check(0<a.take<=STRIPE and 0<=a.lane<a.lanes<=k//STRIPE and 0<a.lr<=.003
          and 1<=a.epochs<=12 and 1<=a.batch<=128 and 0<=a.coverage<=1 and
          0<=a.soft<=1 and a.exact>0 and a.root>0 and a.every>=1,'training settings')
    check(a.trial or not (a.limit or a.take<STRIPE or a.stripes),'partial policy')
    check(a.trial or not a.merge or a.lanes==1,'multiple merges')
    check(not a.trial or not a.merge,'trial cannot publish')
    a.out.mkdir(parents=True,exist_ok=True)
    required=(256 if a.trial else 1600)*1024**2
    check(shutil.disk_usage(a.out).free>required,'not enough space')
    cfg=dict(code=fingerprint(),index=file_sha(a.index),dataset=splits,base=file_sha(a.base),
             **{k:getattr(a,k) for k in ('seed','epochs','batch','lr','coverage','label','soft',
                                        'root','exact','novisit','limit','take','trial')})
    marker=a.out/'config.json'
    if marker.exists():check(json.loads(marker.read_text())==cfg,'changed continuation settings')
    else:
        # Separate temporary files allow identical lane setups to start concurrently.
        tmp=marker.with_suffix(f'.lane{a.lane}.part')
        tmp.write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n')
        try:marker.hardlink_to(tmp)
        except FileExistsError:check(json.loads(marker.read_text())==cfg,'lane settings')
        finally:tmp.unlink()
    if a.merge:return finish(a,cfg,tensors['routing'])
    policy=Policy(a.index,a.base,capacity=1)
    for p in policy.net.parameters():p.requires_grad_(False)
    for p in parameters(policy.net).values():p.requires_grad_(True)
    chosen=a.stripes or list(range(a.lane,k//STRIPE,a.lanes))
    check(len(set(chosen))==len(chosen) and all(0<=i<k//STRIPE for i in chosen),'bad stripes')
    print('setup',a.lane,chosen,round(time.process_time()-start,2),round(time.monotonic()-begin,2))
    new=0
    all_books=[]
    for i in chosen:
        lo=i*STRIPE;hi=lo+STRIPE
        log=a.out/f'log-{i:04d}.json'
        shard=a.out/'policy'/part_name(i)
        if log.exists():
            book=json.loads(log.read_text())
            check(book['config']==cfg and book['lo']==lo and book['hi']==hi,'settings')
            if not a.trial:check(book['sha']==file_sha(shard),'bad export')
            all_books.append(book)
            continue
        start_cpu=time.process_time();wall=time.monotonic()
        ids=list(range(lo,hi))
        random.Random(2089+i).shuffle(ids)
        ids=sorted(ids[:a.take])
        train=group(records(db,'fit',i,a.limit),ids,False,a.label=='witness',a.novisit)
        dev=group(records(db,'dev',i,0),ids,True,False,False)
        recovery=a.out/f'cursor-{i:04d}.safetensors'
        state=dict(config=cfg,lo=lo,hi=hi,experts=[],cpu=0.,wall=0.)
        completed=[]
        if recovery.exists():
            state,old=weights(recovery)
            check(state['config']==cfg and state['lo']==lo and state['hi']==hi,'resume settings')
            check([e['index'] for e in state['experts']]==ids[:len(state['experts'])],'resume order')
            if not a.trial:
                completed=[{name:old[name][j] for name in old} for j in range(len(state['experts']))]
                for payload in completed:expand(payload,policy.base)
            print('resumed',lo,len(state['experts']))
        prior=state['cpu'],state['wall']
        def elapsed():
            state.update(cpu=prior[0]+time.process_time()-start_cpu,wall=prior[1]+time.monotonic()-wall,
                         peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_seconds=0)
        def pack():
            if a.trial:return {'cursor':torch.tensor([len(state['experts'])])}
            return {name:torch.stack([item[name] for item in completed]) for name in completed[0]}
        for r in ids[len(state['experts']):]:
            payload,evidence=adapt(a,r,train[r],dev[r],policy)
            if not a.trial:completed.append(payload)
            state['experts'].append(evidence)
            new+=1
            if len(state['experts'])%a.every==0 or new==a.until:
                elapsed()
                store(recovery,pack(),state)
                print('saved',i,len(state['experts']),round(state['cpu'],3),round(state['wall'],3))
                if new==a.until:return
        if not a.trial:
            state['sha']=store(shard,pack(),dict(config=cfg,lo=lo,hi=hi,kind=KIND))
            check(state['sha']==file_sha(shard),'changed stripe')
        elapsed()
        write(log,state)
        recovery.unlink(missing_ok=True)
        all_books.append(state)
        result=collect([state])
        print('stripe',i,result['total']['rows'],result['before'].get('cells_hit',0),
              result['after'].get('cells_hit',0),result['after'].get('cells',0),round(state['cpu'],3))
    if a.trial or a.lanes>1:
        summary=collect(all_books)
        write(a.out/f'lane-{a.lane}.json',dict(config=cfg,stripes=chosen,summary=summary))
        print('partial',summary['total'],summary['before'],summary['after'])
    else:finish(a,cfg,tensors['routing'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['data','out']:p.add_argument(field,type=Path)
    p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--label',choices=tuple(LABELS),default='cells')
    p.add_argument('--stripes',type=int,nargs='+')
    for k in ['novisit','trial','merge']:p.add_argument('--'+k,action='store_true')
    for name,v in dict(seed=167,epochs=2,batch=40,every=4,until=0,limit=0,take=32,lanes=1,lane=0,
                       lr=.00018,coverage=.25,soft=.15,exact=1.4,root=1.25).items():
        p.add_argument('--'+name,type=type(v),default=v)
    run(p.parse_args())
