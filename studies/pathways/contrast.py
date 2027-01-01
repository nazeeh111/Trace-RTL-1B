"""Train cost-sensitive expert continuations on counterfactual edit trees.

The decision is a signed gate plus a pair of last-use bits. For each
pair of observed successful programs, cancel the ready decisions that
are available in both. Compare probability mass only where a decision
would separate those continuations. Anchor odds at the frozen parent.
Never execute a learned rule as a proof.
"""
import credit,delta_chain
from credit import (Path,BASE,raw,sha,check,freeze,json,open_source,Counter,defaultdict,torch,Tree,
        np,zlib,weights,file_sha,argparse,resource,cpu)
from delta_chain import V4,PARENT,ARMS,FORMAT,book as read_book,extend
import experts as e
from experts import (math,time,random,nn,assign,parameters,pack,sizes,part_name,load,
    torch,expand,compress,recover,load_stripe,save_state,write,snapshot,chunks,summary)
from itertools import combinations
from contextlib import closing


def trainer():return sha(Path(__file__).read_bytes()+delta_chain.code().encode())


def cohort(db,settings,old,prior):
    check(settings['engine']==credit.code() and settings['archives']==credit.ARCHIVES,'wrong lessons')
    check(e.digest_db(old,1024)==prior['settings']['corpus'],'different V4 training examples')
    parents,tags=e.overlap(old,1024)
    groups=[]
    fit=[]
    dev=[]
    for start,stop in ((0,6567),(10000,1388)):
        for pos in range(0,settings['limit'] or stop,16):
            i=start+pos
            row=db.execute('select stamp from audit where i=?',(i,)).fetchone()
            check(row is not None,'incomplete intervention group '+str(i))
            info=json.loads(row[0])
            rows=db.execute('select i,part,n,m,digest from records where i=? order by part,n',(i,)).fetchall()
            check(info['i']==i and info['digest']==sha(raw(rows)) and
                sum(r[3] for r in rows)==info['counts'].get('states',0),'group checksum')
            groups.append([i,info['key'],info['digest']])
            (fit if i<10000 else dev).append(i)
    check([k for k, in db.execute('select i from audit order by i')]==fit+dev,'extra groups')
    # The complete V4 fit set and all V5 training signatures are excluded
    # from the internal validation subset. Selection is global across experts.
    for h,payload in db.execute('select digest,body from records where i<10000'):
        check(h==sha(payload),'bad training source')
        for _,row in json.loads(zlib.decompress(payload)):
            parents.add(row[-3])
            tags.add(row[-2])
    stamp=dict(settings=settings,cohort=sha(raw(groups)),blocked=sha(raw([sorted(parents),sorted(tags)])))
    return stamp,(parents,tags)


def groups(db,part,reserved):
    families,tags=reserved
    data=defaultdict(list)
    counts=Counter()
    seen=set()
    query='select i,n,m,digest,body from records where part=? order by i,n'
    for i,n,m,digest,payload in db.execute(query,(part,)):
        check(digest==sha(payload),'changed records')
        group=json.loads(zlib.decompress(payload))
        check(len(group)==m,'missing observations')
        fold='fit' if i<10000 else 'dev'
        for k,row in group:
            origin,tag,sig=row[-3:]
            check(k//32==part and len(row[0][0])==n and sig==sha(raw(row[0][:2])),'routing identity')
            if sig in seen or (fold=='dev' and (origin in families or tag in tags)):
                counts['related']+=1
                continue
            seen.add(sig)
            data[k,fold,n].append(row)
            counts[fold]+=1
    return data,dict(counts)


def comparisons(inc,key,arm):
    # One fixed permutation of terminal prices per state, including ties.
    costs=[x[0] for x in inc]
    if arm=='shuffle':
        random.Random(int(key[:16],16)).shuffle(costs)
    for i,j in combinations(range(len(inc)),2):
        a,b=inc[i],inc[j]
        s,t=set(a[2]),set(b[2])
        if arm=='single' and max(a[1],b[1])>1:continue
        if arm!='intact':
            s,t=s-t,t-s
        if s and t:
            yield sorted(s),sorted(t),costs[j]-costs[i]


def derive(sets,k,tree,cfg):
    data=defaultdict(dict)
    for (idx,fold,n),rows in sets.items():
        if k!=idx:continue
        labels=[]
        pairs=[]
        for entry,inc,miss,origin,tag,sig in rows:
            ids=entry[-1]
            charge=[min(a for a,h,g in inc if r in g) for r in ids]
            labels.append([entry,charge,[0.]*len(ids),miss,origin,tag,sig])
            pairs.append(list(comparisons(inc,sig,cfg['arm'])))
        blocks=[e.labels(n,labels[i:i+96],tree,k) for i in range(0,len(rows),96)]
        x,r,y,area,miss,root,_=[torch.cat(v) for v in zip(*blocks,strict=True)]
        m=max(1,max(map(len,pairs)))
        h=max([1]+[max(len(a),len(b)) for items in pairs for a,b,g in items])
        check(m<=78 and h<=32,'trajectory cap')
        indices=np.full((len(rows),m,2,h),-1,dtype=np.int16)
        gap=np.zeros((len(rows),m),dtype=np.float32)
        for i,items in enumerate(pairs):
            for j,(a,b,g) in enumerate(items):
                indices[i,j,0,:len(a)]=a
                indices[i,j,1,:len(b)]=b
                gap[i,j]=g
        data[fold][n]=[x,r,y,area,miss,root,torch.from_numpy(indices),torch.from_numpy(gap)]
    return data['fit'],data['dev']


def policy(net,n,x,r):
    g,u,_=net(x,n,r)
    joint=g.log_softmax(1).unsqueeze(-1)+u.masked_fill(~r[...,0].bool(),-1.e4).log_softmax(2)
    return g,joint.flatten(1)


def odds(joint,index):
    # Unnormalized log masses. The normalizer of the policy cancels.
    v=joint.gather(1,index.flatten(1).long().clamp_min(0)).reshape(index.shape)
    y=v.masked_fill(index<0,-1.e4).logsumexp(3)
    return y[...,0]-y[...,1]


@torch.no_grad()
def reference(net,sets):
    net.eval()
    for n,d in sets.items():
        x,r,index=d[0],d[1],d[6]
        d.append(torch.cat([odds(policy(net,n,x[i:i+48],r[i:i+48])[1],index[i:i+48])
                          for i in range(0,len(x),48)]))


def objective(net,n,batch,cfg):
    x,r,y,area,miss,root,index,gap,parent=batch
    g,joint=policy(net,n,x,r)
    label=y.flatten(1)
    admitted=joint.masked_fill(~label,-1.e4)
    mass=admitted.logsumexp(1)
    uniform=(label*joint).sum(1)/label.sum(1)
    fit=-(.72*mass+.28*uniform)
    arm=cfg['arm']
    v=area.flatten(1)
    regret=(v-v.amin(1,keepdim=True)).clamp_min(0)
    varying=((regret>1.e-5)&label).any(1)
    if arm=='minimum':
        desired=(-regret/cfg['temp']).masked_fill(~label,-1.e4).softmax(1)
        fit=fit+cfg['price']*(mass-(desired*joint).sum(1))*varying
    score=odds(joint,index)
    paired=gap.abs()>1.e-5
    if arm not in ('imitate','refute','minimum'):
        # Soft preferences avoid treating a marginal saving as certainty.
        # The likelihood ratio compares observed *sets* of ready actions.
        logit=score if arm=='absolute' else score-parent
        target=(gap/cfg['temp']).sigmoid()
        loss=nn.functional.binary_cross_entropy_with_logits(logit,target,reduction='none')
        fit=fit+cfg['price']*(loss*paired).sum(1)/paired.sum(1).clamp_min(1)
    if arm not in ('imitate','price'):
        fit=fit+cfg['error']*(g.softmax(1)*miss.sqrt()).sum(1)
    loss=fit*(1.+root*(cfg['root']-1.))
    with torch.no_grad():
        ok=label.gather(1,joint.argmax(1,keepdim=True)).squeeze(1)
        cost=regret.gather(1,admitted.argmax(1,keepdim=True)).squeeze(1)
        wrong=miss.gather(1,g.argmax(1,keepdim=True)).squeeze(1)>0
        q=Counter(states=len(x),first=int(root.sum()),hits=int(ok.sum()),early=int((root&ok).sum()),
            comparing=int(varying.sum()),best=int(((cost<1.e-5)&varying).sum()),regret=float(cost.sum()),
            decisions=int(paired.sum()),ordered=int(((gap*score)>0).sum()),
            refuted=int(wrong.sum()),zero_mass=float((-mass).sum()),loss=float(loss.sum()))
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


def adapt(net,initial,train,valid,cfg,k):
    assign(net,initial)
    reference(net,train)
    reference(net,valid)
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


def one(part,job,cfg,args,db,reserved,header,tree,net,base,v4):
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
        check(meta==dict(job=job,format=e.FORMAT,experts=saved['experts'],part=part),'resume metadata')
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
    sets,info=groups(db,part,reserved)
    book['counts']=info
    _,all_tensors=weights(parent)
    slot=(1-saved['slot']) if stage.exists() else 0
    for j in range(len(records),32):
        k=32*part+j
        data=derive(sets,k,tree,cfg)
        if not data[0] and not data[1]:
            meta=dict(expert=k,rows=0,before={},after={},epochs=[],changed=0)
        else:
            start=expand({f:v[j] for f,v in all_tensors.items()},base)
            out,meta=adapt(net,extend(start,k,v4),*data,cfg,k)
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
    header,tables=weights(path)
    net,meta=load(anchor)
    check(settings['index']==file_sha(path) and header['code']==e.trained() and header['kind']==e.KIND and
       header['base']==file_sha(anchor) and header['parameters']==sizes(net,1216) and
       meta['precision']=='float32' and len(header['shards'])==38,'wrong trunk')
    info,v4=read_book(a.v4,V4,dict(header,index=file_sha(path)),e.FORMAT)
    old,_=open_source(a.original)
    with closing(old):dataset,reserved=cohort(d,settings,old,info)
    config=dict(code=trainer(),v4=V4,corpus=dataset,base=file_sha(anchor),parent=file_sha(path),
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
    print('trial',job,a.arm,dataset['cohort'],header['parameters'],flush=True)
    if a.merge:
        check(not a.stripes and not a.stop_after,'cannot merge subset')
        finish(a.out,job,config,header)
        return
    order=a.stripes or list(range(38))
    check(len(set(order))==len(order) and all(0<=i<38 for i in order),'stripes')
    tree=Tree(tables['routing'],1216)
    base=snapshot(net)
    for k,v in net.named_parameters():v.requires_grad_(k in base)
    for j in order:
        book=one(j,job,config,a,d,reserved,header,tree,net,base,v4)
        if book is None:return
        print('stripe',j,summary([book])['counts'],flush=True)
    if not a.stripes:finish(a.out,job,config,header)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lessons','original','parts','v4','out'):p.add_argument(k,type=Path)
    for k,v in dict(epochs=4,lr=.00018,temp=1.06,rank=12,seed=7069,every=8,stop_after=0,
            price=2.,error=.6,root=2.,radius=96.,batch=64,gates=4800).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--arm',choices=ARMS,default='contrast')
    p.add_argument('--stripes',type=int,nargs='+')
    p.add_argument('--merge',action='store_true')
    main(p.parse_args())
