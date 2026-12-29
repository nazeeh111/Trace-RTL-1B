"""Continue the experts reached by the new distribution, recording inheritance.

Shards preserve the original residuals exactly for unvisited experts.
Before and after policies share the new trunk. The explicit off arm in
evaluate.py tests whether either set of routed updates earns its cost.
"""
from shared import (Path,torch,stats,load,version,sizes,criterion,parameters,raw,sha,json,file_sha,
                  check,random,math,time,sqlite3,argparse,Counter,defaultdict,resource,BASE,INDEX,
                  code as shared_code,Dataset)
from samples import read_rows,stages,materialize
from routing_data import (compress,expand,snapshot,store,weights,Tree,part_name,SPARSE,signature)
from switch_live import moments
from fusion import PURE

KIND='conditional-liveness-v1'


def code():return sha(Path(__file__).read_bytes()+shared_code().encode())


def assign(net,values):
    live=parameters(net)
    check(set(live)==set(values),'FFN schema')
    with torch.no_grad():
        for k,t in live.items():t.copy_(values[k])


def chunks(group,max_batch,gates,shuffle=None):
    pending=[]
    total=0
    chunks=[]
    for n,w in sorted(group.items()):
        ids=list(range(len(w[0])))
        if shuffle:shuffle.shuffle(ids)
        step=min(max_batch,max(1,gates//(5*n*(n-1)//2)))
        for start in range(0,len(ids),step):
            idx=torch.tensor(ids[start:start+step])
            if total>0 and total+len(idx)>max_batch:
                chunks.append((total,pending))
                pending=[]
                total=0
            pending.append((n,w,idx))
            total+=len(idx)
    if total:chunks.append((total,pending))
    if shuffle:shuffle.shuffle(chunks)
    for count,chunk in chunks:yield count,[(n,[x[idx] for x in w]) for n,w,idx in chunk]


def groups(a,db,part,cfg,tree):
    cut=cfg['source']['fit']
    all_=defaultdict(list)
    for fold,lo,hi in [('fit',0,cut),('valid',cut,cfg['source']['end'])]:
        for r,row in read_rows(db.execute('select digest,body from records where part=? and i>=? and i<? order by i,n',
                  (part,lo,hi))):
            check(r//32==part,'part number')
            all_[r,fold,len(row[0])].append(row)
    output=defaultdict(dict)
    for (r,fold,n),rows in sorted(all_.items()):
        bags=[]
        for j in range(0,len(rows),128):
            data=materialize(n,rows[j:j+128])
            x=data[0]
            live=torch.zeros(*x.shape[:2],53,dtype=x.dtype)
            live[:,:,PURE]=x[:,:,:len(PURE)]
            check((tree(moments(live))==r).all(),'route mismatch')
            bags.append(data)
        output[r,fold][n]=[torch.cat(buf) for buf in zip(*bags,strict=True)]
    return output


@torch.no_grad()
def metric(net,data,a):
    net.eval()
    q=Counter()
    for total,b in chunks(data,a.batch,a.gates):
        for n,items in b:
            loss,part=criterion(net,n,items,a.uniform,a.root,a.value)
            check(math.isfinite(part['loss']),'validation loss')
            q.update(part)
    return dict(q)


def adapt(a,net,base,k,payload,fit,valid):
    initial=expand(payload,base)
    assign(net,initial)
    count=sum(len(w[0]) for w in fit.values())
    before=metric(net,valid,a)
    meta=dict(expert=k,rows=count,before=before,epochs=[],changed=0,after=before,rms=0.)
    if not count:return payload,meta
    natural=math.sqrt(count/(count+a.radius))
    trainable=list(parameters(net).values())
    opt=torch.optim.AdamW(trainable,lr=a.lr*natural,weight_decay=0.,foreach=False)
    for j in range(a.epochs):
        net.train()
        rng=random.Random(a.seed+k*10007+j)
        for g in opt.param_groups:g['lr']=a.lr*natural*(.3+.7*math.cos(.5*math.pi*j/a.epochs)**2)
        stats_=Counter()
        for total,batch in chunks(fit,a.batch,a.gates,rng):
            opt.zero_grad(set_to_none=True)
            for n,items in batch:
                loss,acc=criterion(net,n,items,a.uniform,a.root,a.value)
                check(math.isfinite(acc['loss']),'expert loss')
                (loss*len(items[0])/total).backward()
                stats_.update(acc)
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            opt.step()
            stats_.update(steps=1,norm=float(norm))
        check(stats_['states']==count,'dropped row')
        meta['epochs'].append(dict(stats_))
    state=snapshot(net)
    encoded=compress(state,base)
    learned=expand(encoded,base)
    changed=sum(int((t!=initial[k]).sum()) for k,t in learned.items())
    mse=sum(float((t-state[k]).square().sum()) for k,t in learned.items())/sum(t.numel() for t in state.values())
    check(changed and math.isfinite(mse),'empty step')
    assign(net,learned)
    meta.update(after=metric(net,valid,a),changed=changed,rms=math.sqrt(mse))
    return encoded,meta


def pack(rows):return {k:torch.stack([row[k] for row in rows]) for k in rows[0]}


def stripe(a,part,cfg,source,tree,net,base,db,done):
    dest=a.out/'policy'/part_name(part)
    log=a.out/('e%02d.json'%part)
    resume=log.with_suffix('.safetensors')
    if log.exists():
        d=json.loads(log.read_bytes())
        check(d['config']==cfg and d['sha']==file_sha(dest),'completed shard')
        return done,d
    wall=time.monotonic()
    cpu=time.process_time()
    orig=a.parts/part_name(part)
    check(file_sha(orig)==source['sha'],'parent checksum')
    data=groups(a,db,part,cfg['routing'],tree)
    header,tensors=weights(orig)
    lo,hi=source['lo'],source['hi']
    check(hi-lo==32 and lo==part*32 and all(len(t)==32 for t in tensors.values()),'stripe width')
    current=dict(config=cfg,lo=lo,hi=hi,experts=[],cpu=0.,wall=0.,peak=0)
    rows=[]
    if resume.exists():
        current,checkpoint=weights(resume)
        check(current['config']==cfg and current['lo']==lo and current['hi']==hi and
            [e['expert'] for e in current['experts']]==list(range(lo,lo+len(current['experts']))),'recovery')
        rows=[{k:t[i] for k,t in checkpoint.items()} for i in range(len(current['experts']))]
        for row in rows:expand(row,base)
        print('resumed',part,len(rows),flush=True)
    used=current['cpu'],current['wall']
    def elapsed():
        current.update(cpu=used[0]+time.process_time()-cpu,wall=used[1]+time.monotonic()-wall,
              peak=max(current['peak'],resource.getrusage(0).ru_maxrss))
    for i in range(len(rows),hi-lo):
        k=i+lo
        row={name:v[i] for name,v in tensors.items()}
        w,z=adapt(a,net,base,k,row,data[k,'fit'],data[k,'valid'])
        current['experts'].append(z)
        rows.append(w)
        done+=1
        if len(rows)%a.every==0 or done==a.until:
            elapsed()
            store(resume,pack(rows),current)
            print('saved',part,len(rows),sum(e['rows'] for e in current['experts']),
                    round(current['cpu'],3),round(current['wall'],3),current['peak'],flush=True)
            if done==a.until:return done,None
    current['sha']=store(dest,pack(rows),dict(kind=KIND,config=cfg,lo=lo,hi=hi))
    check(file_sha(dest)==current['sha'],'bad stripe')
    elapsed()
    tmp=log.with_suffix('.json.tmp')
    tmp.write_bytes(raw(current)+b'\n')
    tmp.replace(log)
    resume.unlink(missing_ok=True)
    return done,current


def aggregate(books):
    q=Counter()
    before=Counter()
    after=Counter()
    for part in books:
        q.update(cpu=part['cpu'],wall=part['wall'])
        for m in part['experts']:
            before.update(m['before'])
            after.update(m['after'])
            q.update(rows=m['rows'],trained=int(m['rows']>0),inherited=int(not m['rows']),
                changed=m['changed'],updates=sum(r['steps'] for r in m['epochs']))
    return dict(before=dict(before),after=dict(after),counts=dict(q))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    db=sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro',uri=True)
    routing=stages(db)
    cache=Dataset(argparse.Namespace(data=a.cache,fit=0,valid=0,smoke=False))
    check(cache.cfg['source']==routing['source'],'incompatible cached samples')
    model,trained=load(a.base)
    recipe=trained['training']['recipe']
    check(trained['precision']=='float32' and recipe['code']==shared_code() and
        (a.trial or (recipe['samples']==cache.sig and not recipe['smoke'])),'wrong base or samples')
    upstream,routes=weights(INDEX)
    count=upstream['parameters']['experts']
    check(count==1216 and upstream['kind']==SPARSE and upstream['code']==signature()
       and file_sha(BASE/'base.safetensors')==upstream['base'],'parent identity')
    tree=Tree(routes['routing'],count)
    base=snapshot(model)
    for k,v in snapshot(load_parent()).items():check(torch.equal(v,base[k]),'parent FFN modified')
    for k,t in model.named_parameters():t.requires_grad_(k in base)
    opts={k:v for k,v in vars(a).items() if k not in ('data','cache','base','parts','out','merge','until','stripes','every')}
    cfg=dict(code=code(),base=file_sha(a.base),routing=routing,prior=file_sha(INDEX),**opts)
    a.out.mkdir(parents=True,exist_ok=True)
    print(sha(raw(cfg)),sizes(model,count),flush=True)
    chosen=a.stripes if a.stripes else list(range(len(upstream['shards'])))
    check(len(set(chosen))==len(chosen) and all(0<=i<38 for i in chosen),'shard selection')
    if a.merge:check(not a.stripes and not a.trial and not a.until,'non-production merge')
    done=0
    records=[]
    for i in chosen:
        if a.merge:check((a.out/('e%02d.json'%i)).exists(),'missing shard')
        done,summary=stripe(a,i,cfg,upstream['shards'][i],tree,model,base,db,done)
        if summary is None:return
        records.append(summary)
        print('shard',i,aggregate([summary])['counts'],flush=True)
    report=aggregate(records)
    if a.merge:
        shards=[dict(lo=r['lo'],hi=r['hi'],sha=r['sha']) for r in records]
        meta=dict(kind=KIND,code=code(),base=cfg['base'],config=cfg,parameters=sizes(model,count),
              shards=shards,summary=report)
        totals=report['counts']
        fit=routing['source']['fit']
        n=db.execute('select sum(m) from records where i<?',(fit,)).fetchone()[0]
        val=db.execute('select sum(m) from records where i>=?',(fit,)).fetchone()[0]
        check(totals['trained']+totals['inherited']==count and totals['rows']==n
              and report['before']['states']==report['after']['states']==val,'coverage')
        # Runtime measurements and mutable filesystem paths are never part of a weight identity.
        meta['summary']=dict(counts={k:v for k,v in totals.items() if k not in ('cpu','wall')})
        index=store(a.out/'policy.safetensors',routes,meta)
        (a.out/'coverage.json').write_bytes(raw(dict(index=index,config=cfg,**report))+b'\n')
        print('published index',index,flush=True)
    print(report,flush=True)


def load_parent():
    from routing_data import restore
    return restore(BASE/'base.safetensors')[0]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','cache','base','parts','out'):p.add_argument(k,type=Path)
    p.add_argument('--stripes',type=int,nargs='+')
    p.add_argument('--merge',action='store_true')
    p.add_argument('--trial',action='store_true')
    for k,v in dict(epochs=3,lr=.000087,seed=31583,batch=72,gates=5400,uniform=.23,
                    root=1.55,value=.24,radius=128.,until=0,every=4).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
