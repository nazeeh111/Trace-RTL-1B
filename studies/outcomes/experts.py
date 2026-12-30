"""Continue the full routed Transformer on a matched construction cohort.

We optimize dense FFN weights for each visited expert. Only after the
trajectory update do we compress the delta relative to that same V3
expert. This avoids storing a further GB for each ablation. Dispatch and
the rest of the model are frozen. Each worker owns disjoint expert ranges.
"""
from teaching import (Path,sys,sha,raw,check,cpu,resource,Counter,sqlite3,task,json,
        freeze,argparse,STUDY,BASE,Tree,weights,file_sha,torch,defaultdict,
        np,zlib,open_source,code as corpus)
from adapt import (parameters,load,snapshot,part_name,assign,expand,store,chunks,pack,
        sizes,moments,PURE,materialize,code as trained,KIND)
from decision import quantized
from torch import nn
import math,random,time


ARMS=('consequence','behavior','counterexample','implementation','shuffle')
FORMAT='routed-postmap-delta-1'


def code():return sha(Path(__file__).read_bytes()+(corpus()+trained()).encode())


def digest_db(db,end):
    cfg=json.loads(db.execute('select stamp from settings where i=0').fetchone()[0])
    check(cfg['engine']==corpus() and 8<=end<=1024 and not end%8,'teaching scope')
    batches=[]
    for i in range(0,end,8):
        a=db.execute('select stamp from audit where i=?',(i,)).fetchone()
        check(a is not None,'incomplete group '+str(i))
        info=json.loads(a[0])
        digests=db.execute('select i,part,n,m,digest from records where i=? order by part,n',(i,)).fetchall()
        check(info['i']==i and info['digest']==sha(raw(digests)) and
              info['counts']['states']==sum(v[3] for v in digests),'bad group')
        batches.append([i,info['key'],info['digest']])
    return dict(settings=cfg,cohort=sha(raw(batches)))


def labels(n,rows,tree,k):
    x,r,y,_=materialize(n,[z[0] for z in rows])
    col=torch.zeros(*x.shape[:2],53,dtype=x.dtype)
    col[:,:,PURE]=x[:,:,:len(PURE)]
    check((tree(moments(col))==k).all(),'expert assignment')
    flags=torch.zeros(len(rows),dtype=torch.bool)
    costs=torch.full(y.shape,1.e5)
    shuffled=torch.full_like(costs,1.e5)
    witness=torch.empty(y.shape[:2],dtype=torch.float32)
    for i,(entry,area,slack,counts,origin,tag,key) in enumerate(rows):
        check(len(area)==len(entry[-1])==len(slack) and min(slack)>=0 and min(area)>=0,'implementation')
        ids=entry[-1]
        ix=torch.tensor(ids)
        a=torch.tensor(area)
        costs[i].flatten()[ix]=a
        perm=list(range(len(a)))
        rng=random.Random(int(key[-12:],16))
        rng.shuffle(perm)
        shuffled[i].flatten()[ix]=a[perm]
        flags[i]=entry[3]==0
        witness[i]=torch.tensor(counts,dtype=torch.float32)/task(entry)[1].mask.bit_length()
    check((costs.lt(1.e4)==y).all() and (shuffled.lt(1.e4)==y).all() and
        0.<=witness.min()<=witness.max()<=1. and (witness[y.any(-1)]==0).all(),'label alignment')
    return x,r,y,costs,witness,flags,shuffled


def groups(db,part,end,tree,reserved):
    # Do not condition data inclusion on a model's score or its price.
    sets=defaultdict(list)
    seen=set()
    tags=set()
    parents=set()
    counts=Counter()
    total=0
    for fold in ('fit','dev'):
        newtags=set()
        newparents=set()
        for i,n,m,digest,body in db.execute(
              'select i,n,m,digest,body from records where i<? and part=? order by i,n',(end,part)):
            if (fold=='dev')!=(i//8%5==4):continue
            check(sha(body)==digest,'record checksum')
            entries=json.loads(zlib.decompress(body))
            check(m==len(entries),'record length')
            for k,row in entries:
                check(k//32==part and len(row[0][0])==n,'expert record')
                total+=1
                origin,tag,sig=row[-3:]
                if sig in seen or origin in parents or tag in tags:
                    counts['duplicate_or_related']+=1
                    continue
                seen.add(sig)
                newtags.add(tag)
                newparents.add(origin)
                counts[fold]+=1
                sets[k,fold,n].append(row)
        parents.update(newparents)
        tags.update(newtags)
        if fold=="fit":
            parents.update(reserved[0])
            tags.update(reserved[1])
    check(sum(counts.values())==total,'incomplete split')
    return sets,dict(counts)


def derive(sets,k,tree):
    # Materialize only this expert's inputs. A large stripe may hold many
    # unvisited experts that do not need an optimizer or a feature cache.
    data=defaultdict(dict)
    for (idx,fold,n),rows in sets.items():
        if idx!=k:continue
        pieces=[labels(n,rows[i:i+96],tree,k) for i in range(0,len(rows),96)]
        data[fold][n]=[torch.cat(v) for v in zip(*pieces,strict=True)]
    return data['fit'],data['dev']


def objective(net,n,batch,cfg):
    x,r,target,area,miss,first,shuffled=batch
    g,u,c=net(x,n,r)
    m=r[...,0].bool()
    joint=(g.log_softmax(1).unsqueeze(-1)+u.masked_fill(~m,-1.e4).log_softmax(2)).flatten(1)
    label=target.flatten(1)
    # Positive coverage is common to all arms. The price preference acts
    # on witnessed siblings and cannot create a new feasibility assertion.
    admitted=joint.masked_fill(~label,-1.e4)
    mass=admitted.logsumexp(1)
    uniform=(label*joint).sum(1)/label.sum(1)
    fit=-(.72*mass+.28*uniform)
    kind=cfg['arm']
    measure=shuffled if kind=='shuffle' else area
    v=measure.flatten(1)
    cheapest=v.amin(1)
    gap=(v-cheapest[:,None]).clamp_min(0)
    varying=((gap>1.e-5)&label).any(1)
    desired=(-gap/cfg['temp']).masked_fill(~label,-1.e4).softmax(1)
    conditional=mass-(desired*joint).sum(1)
    if kind in ('consequence','implementation','shuffle'):
        fit=fit+cfg['price']*conditional*varying
    # The counterexample is specific to a fixed consumer suffix. Preserve
    # the distance for *all* gate substitutions, including rare failing
    # rows, without hard masking an unseen feasible alternative.
    error=(g.softmax(1)*miss.sqrt()).sum(1)
    if kind in ('consequence','counterexample','shuffle'):
        fit=fit+cfg['error']*error
    loss=fit*(1.+first*(cfg['root']-1.))
    with torch.no_grad():
        hit=label.gather(1,joint.argmax(1,keepdim=True)).squeeze(1)
        choice=admitted.argmax(1,keepdim=True)
        regret=(area.flatten(1).gather(1,choice).squeeze(1)-cheapest).clamp_min(0)
        wrong=miss.gather(1,g.argmax(1,keepdim=True)).squeeze(1)>0
        q=Counter(states=len(x),first=int(first.sum()),hits=int(hit.sum()),early=int((first&hit).sum()),
                 comparing=int(varying.sum()),best=int(((regret<1.e-5)&varying).sum()),
                 refuted=int(wrong.sum()),regret=float(regret.sum()),
                 zero_mass=float((-mass).sum()),loss=float(loss.sum()))
    return loss.mean(),q


@torch.no_grad()
def evaluate(net,data,cfg):
    net.eval()
    stats=Counter()
    for size,items in chunks(data,cfg['batch'],cfg['gates']):
        for n,b in items:
            _,q=objective(net,n,b,cfg)
            stats.update(q)
    return dict(stats)


def compress(after,base,rank):
    """Encode a full update in a fixed low-rank, signed representation."""
    result={}
    for k,v in after.items():
        d=(v-base[k]).detach()
        if d.ndim==1:
            result[k]=d
            continue
        u,s,vh=torch.linalg.svd(d,full_matrices=False)
        left=u[:,:rank]*s[:rank].sqrt()
        right=vh[:rank]*s[:rank].sqrt()[:,None]
        # Neither sign of a singular-vector pair changes the product.
        # Fix it before export, so repeated decompositions compare easily.
        p=right.gather(1,right.abs().argmax(1,keepdim=True)).sign()
        sign=torch.where(p==0,1,p)
        for name,m in [('a',left*sign.T),('b',right*sign)]:
            result[k+'.'+name],result[k+'.'+name+'.scale']=quantized(m)
    return result


def recover(payload,base,scale=1.):
    expected=set()
    result={}
    for k,v in base.items():
        if v.ndim==1:
            expected.add(k)
            d=payload[k]
            check(d.dtype==torch.float32,'bias type')
        else:
            def factor(s):
                key=k+'.'+s
                expected.update([key,key+'.scale'])
                a=payload[key]
                t=payload[key+'.scale']
                check(a.ndim==2 and a.dtype==torch.int8 and t.dtype==torch.float32 and
                      t.shape==(len(a),) and bool((t>0).all()),'factor')
                return a.float()*t[:,None]
            x=factor('a')
            y=factor('b')
            check(1<=len(y)<=32 and x.shape[1]==len(y),'rank')
            d=x@y
        check(d.shape==v.shape and torch.isfinite(d).all(),'update')
        result[k]=v+scale*d
    check(expected==set(payload),'unexpected key')
    return result


def adapt(net,initial,train,valid,cfg,k):
    assign(net,initial)
    n=sum(len(v[0]) for v in train.values())
    meta=dict(expert=k,rows=n,before=evaluate(net,valid,cfg),epochs=[],changed=0)
    if not n:
        meta['after']=meta['before']
        return None,meta
    live=list(parameters(net).values())
    opt=torch.optim.AdamW(live,lr=cfg['lr'],weight_decay=0.,foreach=False)
    for j in range(cfg['epochs']):
        net.train()
        stats=Counter()
        rng=random.Random(cfg['seed']+k*10007+j)
        opt.param_groups[0]['lr']=cfg['lr']*math.sqrt(n/(cfg['radius']+n))*(
            .3+.7*math.cos(.5*math.pi*j/cfg['epochs'])**2)
        for size,items in chunks(train,cfg['batch'],cfg['gates'],rng):
            opt.zero_grad(set_to_none=True)
            for width,b in items:
                loss,acc=objective(net,width,b,cfg)
                check(torch.isfinite(loss),'invalid loss')
                (loss*len(b[0])/size).backward()
                stats.update(acc)
            nn.utils.clip_grad_norm_(live,1.,error_if_nonfinite=True)
            opt.step()
            stats['steps']+=1
        check(stats['states']==n,'lost state')
        meta['epochs'].append(dict(stats))
    state=snapshot(net)
    meta['dense']=evaluate(net,valid,cfg)
    packed=compress(state,initial,cfg['rank'])
    recon=recover(packed,initial)
    meta['changed']=sum(int((recon[j]!=initial[j]).sum()) for j in initial)
    energy=sum(float((state[j]-initial[j]).square().sum()) for j in initial)
    loss=sum(float((state[j]-recon[j]).square().sum()) for j in initial)
    meta['energy']=energy
    meta['mse']=loss
    check(energy>0 and meta['changed'] and math.isfinite(loss),'no parameter update')
    assign(net,recon)
    meta['after']=evaluate(net,valid,cfg)
    return packed,meta


def overlap(db,end):
    parents=set()
    tags=set()
    for i,h,t in db.execute('select i,digest,body from records where i<? order by i,part,n',(end,)):
        if (i//8)%5==4:continue
        check(sha(t)==h,'bad split source')
        for k,row in json.loads(zlib.decompress(t)):
            parents.add(row[-3])
            tags.add(row[-2])
    return parents,tags


def load_stripe(folder,part,job):
    book=json.loads((folder/('stripe%02d.json'%part)).read_bytes())
    file=folder/part_name(part)
    check(book['job']==job and book['part']==part and book['sha']==file_sha(file),'checkpoint changed')
    meta,state=weights(file)
    check(meta==dict(job=job,format=FORMAT,experts=book['experts'],part=part),'checkpoint header')
    check(len(book['records'])==32 and [z['expert'] for z in book['records']]==list(range(32*part,32*(part+1))),
           'expert order')
    check(book['experts']==[v['expert'] for v in book['records'] if v['rows']>0],'expert coverage')
    if not book['experts']:check(not state,'unused stripe')
    else:check(state and all(len(q)==len(book['experts']) for q in state.values()),'stripe width')
    return book,state


def save_state(name,rows,items,summary):
    keys=[v['expert'] for v in items if v['rows']]
    meta=dict(job=summary['job'],format=FORMAT,experts=keys,part=summary['part'])
    arrays=pack(rows) if rows else {}
    return dict(summary,experts=keys,records=items,sha=store(name,arrays,meta))


def write(path,s):
    tmp=path.with_suffix('.writing')
    tmp.write_bytes(raw(s)+b'\n')
    tmp.replace(path)


def one(part,job,cfg,args,db,reserved,header,tree,net,base):
    dest=args.out
    receipt=dest/('stripe%02d.json'%part)
    path=dest/part_name(part)
    if receipt.exists():return load_stripe(dest,part,job)[0]
    parent=args.parts/part_name(part)
    orig=header['shards'][part]
    check(orig['sha']==file_sha(parent) and orig['lo']==32*part and orig['hi']==32*(part+1),'parent stripe')
    t=cpu()
    wall=time.monotonic()
    stage=receipt.with_suffix('.progress')
    temp=receipt.with_suffix('.progress.safetensors')
    book=dict(job=job,part=part,cpu=0.,wall=0.,peak=0)
    rows=[]
    records=[]
    if stage.exists():
        saved=json.loads(stage.read_bytes())
        check(saved['job']==job and saved['part']==part,'resume identity')
        # Two-phase checkpoint. The committed receipt selects a complete
        # slot even if a crash occurred while writing the alternate one.
        blob=temp.with_suffix('.%d.safetensors'%saved['slot'])
        check(file_sha(blob)==saved['sha'],'resume hash')
        meta,tensors=weights(blob)
        check(meta==dict(job=job,format=FORMAT,experts=saved['experts'],part=part),'resume metadata')
        records=saved['records']
        check([v['expert'] for v in records]==list(range(32*part,32*part+len(records))) and
              [v['expert'] for v in records if v['rows']]==meta['experts'],'resume range')
        rows=[{k:v[i] for k,v in tensors.items()} for i in range(len(meta['experts']))]
        book.update(cpu=saved['cpu'],wall=saved['wall'],peak=saved['peak'])
        print('resumed',part,len(records),flush=True)
    consumed=book['cpu'],book['wall']
    def measure():
        book.update(cpu=consumed[0]+cpu()-t,wall=consumed[1]+time.monotonic()-wall,
                    peak=max(book['peak'],resource.getrusage(0).ru_maxrss))
    sets,info=groups(db,part,cfg['end'],tree,reserved)
    book['counts']=info
    _,all_tensors=weights(parent)
    slot=(1-saved['slot']) if stage.exists() else 0
    for j in range(len(records),32):
        k=32*part+j
        data=derive(sets,k,tree)
        if not data[0] and not data[1]:
            meta=dict(expert=k,rows=0,before={},after={},epochs=[],changed=0)
        else:
            start=expand({f:v[j] for f,v in all_tensors.items()},base)
            out,meta=adapt(net,start,*data,cfg,k)
            if out:rows.append(out)
        records.append(meta)
        if (j+1)%args.every==0 or args.stop_after==j+1:
            measure()
            blob=temp.with_suffix('.%d.safetensors'%slot)
            progress=save_state(blob,rows,records,dict(book,slot=slot))
            write(stage,progress)
            slot=1-slot
            print('checkpoint',part,j+1,len(rows),sum(t['rows'] for t in records),
                  round(book['cpu'],5),book['peak'],flush=True)
            if args.stop_after==j+1:return None
    measure()
    book=save_state(path,rows,records,book)
    write(receipt,book)
    check(load_stripe(dest,part,job)[0]==book,'stripe round trip')
    stage.unlink(missing_ok=True)
    for i in range(2):temp.with_suffix('.%d.safetensors'%i).unlink(missing_ok=True)
    return book


def summary(books):
    counts=Counter()
    training=Counter()
    detail={k:Counter() for k in ('before','dense','after')}
    for book in books:
        counts.update(cpu=book['cpu'],wall=book['wall'],**book['counts'])
        for v in book['records']:
            counts.update(adapted=int(v['rows']>0),inherited=int(v['rows']==0),changed=v['changed'],
                      energy=v.get('energy',0.),lost=v.get('mse',0.))
            for k in detail:detail[k].update(v.get(k,v['before']))
            for stats in v['epochs']:training.update(stats)
    return dict(counts=dict(counts),training=dict(training),**{k:dict(d) for k,d in detail.items()})


def finish(folder,job,config,header):
    books=[]
    records=[]
    size=0
    for j in range(len(header['shards'])):
        info,data=load_stripe(folder,j,job)
        books.append(info)
        records.append(dict(part=j,experts=info['experts'],sha=info['sha']))
        size+=(folder/part_name(j)).stat().st_size
    q=summary(books)
    expected=q['counts']
    check(expected['adapted']+expected['inherited']==1216 and
        expected['fit']*config['epochs']==q['training']['states'] and
        all(expected['dev']==q[k]['states'] for k in ['before','dense','after']),'incomplete training')
    # Performance measurements do not participate in the weight identity.
    meta=dict(kind=FORMAT,job=job,settings=config,parameters=header['parameters'],
         shards=records,compressed_bytes=size,updated=expected['changed'])
    write(folder/'index.json',meta)
    write(folder/'coverage.json',dict(index=file_sha(folder/'index.json'),job=job,
                 peak_kib=max(b['peak'] for b in books),**q))
    print('released',file_sha(folder/'index.json'),size,q,flush=True)


def main(a):
    freeze()
    torch.manual_seed(a.seed)
    check(1<=a.epochs<=12 and 1<=a.rank<=32 and a.temp>0. and a.radius>=1 and a.every>=1 and
          (not a.stop_after or a.stripes and len(a.stripes)==1 and 0<a.stop_after<=32),'configuration')
    d,settings=open_source(a.lessons)
    anchor=BASE/'base.safetensors'
    path=BASE/'policy.safetensors'
    dataset=digest_db(d,a.end)
    header,tables=weights(path)
    net,meta=load(anchor)
    check(settings['index']==file_sha(path) and header['code']==trained() and header['kind']==KIND and
       header['base']==file_sha(anchor) and header['parameters']==sizes(net,1216) and
       meta['precision']=='float32' and len(header['shards'])==38,'wrong trunk')
    config=dict(code=code(),corpus=dataset,base=file_sha(anchor),parent=file_sha(path),
          **{k:v for k,v in vars(a).items() if not isinstance(v,Path) and
             k not in ('stripes','every','merge','stop_after')})
    job=sha(raw(config))
    a.out.mkdir(exist_ok=True,parents=True)
    stamp=a.out/'job.json'
    if stamp.exists():check(stamp.read_bytes()==raw(config)+b'\n','training identity')
    else:
        # Multiple users of this directory are permitted only on disjoint
        # partitions. The launcher writes the immutable plan first.
        with stamp.open('xb') as f:f.write(raw(config)+b'\n')
    print('trial',job,a.arm,a.end,header['parameters'],flush=True)
    if a.merge:
        check(not a.stripes and not a.stop_after,'cannot merge subset')
        finish(a.out,job,config,header)
        return
    order=a.stripes or list(range(38))
    check(len(set(order))==len(order) and all(0<=i<38 for i in order),'stripes')
    reserved=overlap(d,a.end)
    tree=Tree(tables['routing'],1216)
    base=snapshot(net)
    for k,v in net.named_parameters():v.requires_grad_(k in base)
    for j in order:
        book=one(j,job,config,a,d,reserved,header,tree,net,base)
        if book is None:return
        print('stripe',j,summary([book])['counts'],flush=True)
    if not a.stripes:finish(a.out,job,config,header)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lessons','parts','out'):p.add_argument(k,type=Path)
    for k,v in dict(end=1024,epochs=3,lr=.000135,temp=1.6,rank=12,seed=7069,every=8,stop_after=0,
            price=.85,error=.6,root=2.,radius=96.,batch=64,gates=4800).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--arm',choices=ARMS,default='consequence')
    p.add_argument('--stripes',type=int,nargs='+')
    p.add_argument('--merge',action='store_true')
    main(p.parse_args())
