"""Upcycle a scratch Transformer into sparse, separately trained FFNs.

Each row visits one expert. Since shared parameters stay frozen, grouping
updates by expert is exact for independent optimizer states. Keep one set
of Adam moments in memory and checkpoint the in-flight stripe atomically.
"""
from switch_router import StreamManifest,Tree,version,moments,stream
from switch_model import (parameters,snapshot,sizes,compress,expand,Base,KIND,
                          part_name,signature,sha,read,torch,np)
from package import store
from train_operand import host_bytes
from pathlib import Path
from collections import Counter,defaultdict
import sqlite3,json,time,math,shutil,random,resource,argparse,hashlib
from safetensors import safe_open

def write(f,content):
    tmp=f.with_name(f.name+'.new')
    tmp.write_text(json.dumps(content,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(f)

def capacity(args,sizes_,meta):
    db=sqlite3.connect(f'file:{args.data}?mode=ro',uri=True)
    rows=db.execute("select summary from chunks where fold='fit'").fetchall()
    db.close()
    actions=sum(json.loads(s)['actions'] for s, in rows)
    # 53 half features, one label. Leave room for arrays, activations,
    # an atomic snapshot, per-example indexing and Python objects.
    estimate=actions*130+1_750_000_000+sizes_['per_expert']*(28+6*args.stripe)
    disk=sizes_['trainable']*1.1+sizes_['per_expert']*(40+5*args.stripe)+100_000_000
    return dict(host_available=host_bytes(),host_estimate=int(estimate),
                disk_available=shutil.disk_usage(args.out).free,disk_estimate=math.ceil(disk),
                actions=actions,cpu_threads=torch.get_num_threads(),gpu_seconds=0)

def prepare(args,meta,tensors):
    tree=Tree(tensors['routing'],meta['count'])
    groups=[[] for _ in range(tree.k)]
    keys=StreamManifest()
    used=0
    records=[]
    for i,n,tag,x,y in stream(args.data,'fit'):
        if meta['limit']:raise ValueError('use a complete training split')
        stop=used+len(x)
        keys.add(i,n,tag,len(x))
        expected=tensors['ids'][used:stop].numpy()
        assignments=tree(moments(x))
        if not np.array_equal(expected,assignments):raise ArithmeticError('route replay')
        for j,a in enumerate(assignments):groups[a].append((len(records),j))
        records.append((n,x,y));used=stop
    if keys.key()!=meta['source'] or used!=meta['states'] or not all(groups):
        raise ValueError('different data or untrained route')
    if args.permute:
        generator=random.Random(args.seed+2927)
        assignments=[pair for rows in groups for pair in rows]
        generator.shuffle(assignments)
        for j,row in enumerate(groups):
            groups[j]=assignments[-len(row):]
            del assignments[-len(row):]
        if assignments:raise ArithmeticError('permutation')
    return groups,records

def assemble(batch,records):
    buckets=defaultdict(list)
    for i,j in batch:
        n,x,y=records[i]
        buckets[n].append((x[j],y[j]))
    for n,rows in sorted(buckets.items()):
        x,y=zip(*rows)
        yield n,torch.stack(x),torch.stack(y)

def loss(net,n,x,y,coverage):
    logits=net(x,n)
    if not y.any(1).all():raise ArithmeticError('invalid supervision')
    lp=logits.log_softmax(1)
    mass=-lp.masked_fill(~y,-torch.inf).logsumexp(1)
    size=y.sum(1)
    broad=-(lp*y).sum(1)/size-size.float().log()
    total=(1.-coverage)*mass+coverage*broad
    with torch.no_grad():
        hits=y.gather(1,lp.argmax(1,keepdim=True)).sum().item()
        stats=Counter(n=len(y),hit=hits,nll=float(mass.sum()),objective=float(total.sum()),
                      tokens=2*n*len(y),actions=int(y.numel()))
    return total.sum(),stats

def batches(group,args,idx,epoch):
    order=group.copy()
    random.Random(args.seed+10007*idx+epoch).shuffle(order)
    for lo in range(0,len(order),args.batch):
        yield order[lo:lo+args.batch]

def learn(args,groups,records,net,base,idx,state,hist,save):
    expert=parameters(net)
    optim=torch.optim.AdamW(list(expert.values()),lr=args.lr,weight_decay=0.,foreach=False)
    if state:
        if state['expert']!=idx:raise ValueError('resume cursor')
        optim.load_state_dict(state['opt'])
        updates=state['updates']
        source=state['model']
        summary=[Counter(v) for v in state['summary']]
    else:
        updates=0;source=base;summary=[Counter() for i in range(args.epochs)]
    with torch.no_grad():
        for k,p in expert.items():p.copy_(source[k])
    offset=0
    for ep in range(args.epochs):
        for row in optim.param_groups:
            row['lr']=args.lr*(.28+.72*math.cos(math.pi*.5*ep/args.epochs)**2)
        for step in batches(groups[idx],args,idx,ep):
            offset+=1
            if offset<=updates:continue
            optim.zero_grad(set_to_none=True)
            for n,x,y in assemble(step,records):
                objective,stats=loss(net,n,x,y,args.coverage)
                (objective/len(step)).backward()
                summary[ep].update(stats)
            norm=torch.nn.utils.clip_grad_norm_(list(expert.values()),1.,error_if_nonfinite=True)
            optim.step()
            updates+=1;hist['updates']+=1
            summary[ep].update(steps=1,norm=float(norm))
            if hist['updates']%args.every==0 or hist['updates']==args.until:
                save(dict(expert=idx,opt=optim.state_dict(),model=snapshot(net),updates=updates,
                          summary=[dict(q) for q in summary]))
                if hist['updates']==args.until:return None
    if not all(s['n']==len(groups[idx]) for s in summary):raise ArithmeticError('epoch coverage')
    values=compress(snapshot(net),base)
    changed=0;err=0.;energy=0.
    for k,q in expand(values,base).items():
        actual=expert[k].detach()
        changed+=int((q!=base[k]).sum())
        err+=float((q-actual).square().sum())
        energy+=float((actual-base[k]).square().sum())
    if not energy>0 or changed==0:raise ArithmeticError('untrained expert')
    evidence=dict(id=idx,samples=len(groups[idx]),updates=updates,changed=changed,
                  delta_norm=math.sqrt(energy),compression_rmse=math.sqrt(err/sum(q.numel() for q in base.values())),
                  epochs=[dict(v) for v in summary])
    return values,evidence

def record_summary(book,start,begin):
    summary=[Counter() for _ in range(book['config']['epochs'])]
    records=book['experts']
    for rec in records:
        for a,b in zip(summary,rec['epochs'],strict=True):a.update(b)
    for row in summary:
        row.update(hit_rate=row['hit']/row['n'],mean_loss=row['nll']/row['n'])
    cpu=sum(v['cpu'] for v in book['parts'])
    wall=sum(v['wall'] for v in book['parts'])
    params=book['parameters']['trainable']
    return dict(epochs=summary,cpu=cpu,wall=wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               tokens_per_second=sum(q['tokens'] for q in summary)/max(.001,wall),
               tokens_per_cpu_second=sum(q['tokens'] for q in summary)/max(.001,cpu),
               compressed_bytes=sum(v['bytes'] for v in book['parts']),
               min_rows=min(x['samples'] for x in records),max_rows=max(x['samples'] for x in records),
               trained=len(records),changed=sum(x['changed'] for x in records),
               changed_fraction=sum(x['changed'] for x in records)/params,
               current_process=[time.process_time()-start,time.monotonic()-begin])

def run(args):
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    start=time.process_time();begin=time.monotonic()
    if not (1<=args.stripe<=128 and .0<args.lr<=.01 and 0<=args.coverage<=1.
            and 1<=args.epochs<=40 and 1<=args.batch<=256 and args.every>=1):raise ValueError('bounds')
    args.out.mkdir(parents=True,exist_ok=True)
    loc=args.out/'policy'
    loc.mkdir(exist_ok=True)
    meta,tensors=read(args.routing)
    if meta['kind']!='switch-routing-v1' or meta['code']!=version() or meta['base']!=sha(args.base):
        raise ValueError('router identity')
    net=Base(args.base).net.train()
    if net.mode!='scratch':raise ValueError('scratch trunk only')
    for p in net.parameters():p.requires_grad_(False)
    for p in parameters(net).values():p.requires_grad_(True)
    initial=snapshot(net)
    total=meta['count']
    counts=sizes(net,total)
    plan=capacity(args,counts,meta)
    print('capacity',counts,plan,flush=True)
    if args.plan:return
    if plan['host_estimate']>plan['host_available'] or plan['disk_estimate']>plan['disk_available']:
        raise MemoryError('local resource check')
    config=dict(base=meta['base'],routing=sha(args.routing),training=sha(Path(__file__)),features=signature(),
                **{k:getattr(args,k) for k in ('batch','stripe','epochs','seed','lr','coverage','permute')})
    path=args.out/'progress.json'
    state=args.out/'recovery.pt'
    if path.exists():
        book=json.loads(path.read_text())
        if book['config']!=config or book['parameters']!=counts:raise ValueError('training arguments changed')
        for j,part in enumerate(book['parts']):
            if sha(loc/part_name(j))!=part['sha']:raise ValueError('damaged stripe')
    else:book=dict(config=config,parameters=counts,capacity=plan,router=meta,experts=[],parts=[],updates=0)
    groups,records=prepare(args,meta,tensors)
    elapsed=[time.process_time()-start,time.monotonic()-begin]
    print('loaded',sum(map(len,groups)),elapsed,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    book.setdefault('preparation',elapsed)
    while len(book['experts'])<total:
        lo=len(book['experts']);hi=min(lo+args.stripe,total)
        tic=time.process_time();wall=time.monotonic()
        prior=[0.,0.]
        current=None
        traces=[];completed=[]
        hist=dict(updates=book['updates'])
        if state.exists():
            s=torch.load(state,map_location='cpu',weights_only=True)
            if s['config']!=config or s['lo']>lo:raise ValueError('recovery mismatch')
            if s['lo']==lo:
                current=s['current'];prior=s['time'];hist=s['hist'];traces=s['traces'];completed=s['completed']
                print('recovered',lo,len(completed),hist,flush=True)
            del s
        def times():return [time.process_time()-tic+prior[0],time.monotonic()-wall+prior[1]]
        def checkpoint(active):
            tmp=state.with_suffix('.partial')
            torch.save(dict(config=config,lo=lo,hist=hist,traces=traces,completed=completed,
                            time=times(),current=active),tmp)
            tmp.replace(state)
            print('step',hist['updates'],'trained',lo+len(completed),'time',list(map(round,times())),flush=True)
        for j in range(lo+len(completed),hi):
            outcome=learn(args,groups,records,net,initial,j,current,hist,checkpoint)
            current=None
            if outcome is None:return
            payload,evidence=outcome
            completed.append(payload);traces.append(evidence)
        j=len(book['parts'])
        stripe=loc/part_name(j)
        packed={k:torch.stack([d[k] for d in completed]) for k in completed[0]}
        tag=store(stripe,packed,dict(kind=KIND,config=config,lo=lo,hi=hi))
        if sha(stripe)!=tag:raise ArithmeticError('stripe checksum')
        duration=times()
        book['updates']=hist['updates']
        book['experts'].extend(traces)
        book['parts'].append(dict(lo=lo,hi=hi,sha=tag,bytes=stripe.stat().st_size,
                                  cpu=duration[0],wall=duration[1]))
        write(path,book)
        print('stripe',j,hi,'of',total,'CPU,wall',list(map(round,duration)),flush=True)
    index=dict(kind=KIND,base=meta['base'],code=signature(),parameters=counts,config=config,
               shards=[{k:p[k] for k in ('lo','hi','sha')} for p in book['parts']])
    key=store(args.out/'policy.safetensors',{'routing':tensors['routing']},index)
    stats=record_summary(book,start,begin)
    write(args.out/'report.json',dict(book,summary=stats,index=key))
    print('complete',key,stats['trained'],stats['changed_fraction'],stats['cpu'],stats['wall'],flush=True)
    if state.exists():state.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','base','routing','out'):p.add_argument(k,type=Path)
    for name,v in dict(seed=411,epochs=3,batch=32,every=200,until=0,stripe=32).items():
        p.add_argument('--'+name,type=int,default=v)
    p.add_argument('--lr',type=float,default=.00045)
    p.add_argument('--coverage',type=float,default=.22)
    p.add_argument('--permute',action='store_true')
    p.add_argument('--plan',action='store_true')
    run(p.parse_args())
