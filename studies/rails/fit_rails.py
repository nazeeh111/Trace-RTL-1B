"""Train joint energy tensors from measured implementation contrasts.

The primary loss centers the area and delay observations on each
function and topology. The extra contrast gives the difference between
two linked edits made together and the sum of their isolated effects.
Shuffled outcomes, equal-priced substitutions and unconditioned models
are controls. No task is labeled with a preferred code sequence.
"""
from potentials import (Intervals,restore,torch,nn,F,raw,sha,require,save,np)

from potentials import positions,bank,decode,total,code as architecture
from probe import (json,zlib,random,load,library,prepare,setup,protocol,treatments,
               Counter,Path,cpu,argparse,resource,time,db_open,code as experiment)
from audit import write
from dataclasses import dataclass
import math


def code():return sha(Path(__file__).read_bytes()+(architecture()+experiment()).encode())


@dataclass(frozen=True)
class Example:
    context:object
    instructions:object
    target:object
    sizes:object
    samples:tuple
    pairs:tuple
    parent:str


def triple_ids(w,program):
    return [a*100+b*10+c for a,b,c in w.tokenization(program)]


def sample(w,b,rec):
    item=rec['item']
    x=torch.from_numpy(positions(w,b))
    entries=[]
    labels=[]
    counts=[]
    groups={}
    probes=[]
    pair={k:'pair.'+str(k) for k in range(4)}
    for tag,q in item['actions'].items():
        if q['program'] is None:continue
        sig=q['graph']
        v=rec['metrics'][sig]
        if 'area' not in v:continue
        label=[v['area'],2.-v['slack']]
        action=tuple(q['program'])
        probes.append(action)
        if action not in groups:
            groups[action]=len(entries)
            entries.append(triple_ids(w,action))
            labels.append(label)
            counts.append(q['size'])
        for k in pair:
            if tag=='pair.'+str(k):pair[k]=groups[action]
    require(len(labels)>1 and all(min(v)>0 for v in labels),'missing feedback')
    links=tuple(pair.values())
    if not all(type(k)==int for k in links):links=()
    return Example(x,torch.tensor(entries),torch.tensor(labels,dtype=torch.float32),
            torch.tensor(counts,dtype=torch.float32),tuple(probes),links,item['parent'])


def examples(a):
    book=load(a.book)
    data=db_open(a.db)
    config=json.loads(data.execute('select config from header where idx=0').fetchone()[0])
    require(config==protocol(book,argparse.Namespace(**config)),'different campaign')
    train=[]
    valid=[]
    manifest=[]
    lib=library()
    for i,r in enumerate(book['parts']['train'][:a.end]):
        fetched=data.execute('select item from attempts where idx=? and parent=? and fold=?',
                               (i,r['digest'],'train')).fetchone()
        require(fetched,'missing measurement '+str(i))
        rec=json.loads(zlib.decompress(fetched[0]))
        v=rec['item']
        require(rec['seal']==sha(raw(v)) and v['parent']==r['digest']==rec['parent'],'identity')
        w,b,style,rng=prepare(r,lib)
        require(raw(w.network().parts)==raw(v['network']) and raw(b.cols)==raw(v['cols']) and
                raw(b.witness)==raw(v['witness']) and style==v['style'],'different local circuit')
        for k,token in treatments(w,rng,config['samples']):
            require(tuple(v['actions'][k]['program'])==token,'program mismatch')
        q=sample(w,b,rec)
        held=int(r['digest'][:10],16)%7==0
        (valid if held else train).append(q)
        manifest.append([r['digest'],rec['seal'],sha(raw(rec['metrics'])),held])
    require(len(train)+len(valid)==a.end and train and valid,'training subset')
    return train,valid,sha(raw(manifest))


def pack(group,method,seed):
    features=[]
    places=[]
    instructions=[]
    labels=[]
    size=[]
    links=[]
    offset=begin=0
    for q in group:
        m,n=q.instructions.shape
        features.append(q.context)
        places.append(torch.arange(offset,offset+n).repeat(m))
        instructions.append(q.instructions.flatten())
        sel=list(range(m))
        if method=='shuffled':
            random.Random(str(seed)+q.parent).shuffle(sel)
        y=q.target[sel]
        if method=='proxy':y=q.sizes*torch.tensor([[.65,.023]])
        labels.append(y)
        size.append(m)
        if q.pairs:links.append([begin+j for j in q.pairs])
        offset+=n
        begin+=m
    return torch.cat(features),torch.cat(places),torch.cat(instructions),torch.cat(labels),\
            torch.tensor(size),torch.tensor(links,dtype=torch.long).reshape(-1,4)


def centered(values,idx,s):
    pool=torch.zeros(len(s),2).index_add_(0,idx,values)
    return values-(pool/s[:,None])[idx]


def square(z,idx):
    a,b,c,d=z[idx].unbind(1)
    return (a-b)+(d-c)


def forward(model,rows,method,a):
    x,place,ops,y,n,links=pack(rows,method,a.seed)
    ids=torch.repeat_interleave(torch.arange(len(n)),n)
    lengths=torch.tensor([r.instructions.size(1) for r in rows])
    out=model(x,place,ops,*bank())
    pred=torch.segment_reduce(out,'sum',lengths=lengths[ids])
    # Centering eliminates unknown function-dependent additive costs.
    # Divide by sqrt(number of cells) to balance widths on a single
    # correlated sample, and weight each parent by one in total.
    truth=y*torch.tensor([[1.,22.]])
    residual=centered(pred-truth,ids,n)
    denom=lengths.float().sqrt()
    error=residual/denom[ids,None]
    scale=error.new_tensor([[1.,.32]])
    main=F.smooth_l1_loss(error,torch.zeros_like(error),beta=.8,reduction='none')*scale
    objective=(main.sum(1)/n[ids]).mean()*len(ids)/len(n)
    if len(links) and method!='no-interaction':
        joint=square(residual,links)*.25
        by=F.smooth_l1_loss(joint,torch.zeros_like(joint),beta=.8,reduction='none')
        objective=objective+.28*(by*scale).sum(1).mean()
    # Gate-level price is a weak prior for unseen triples. Keep the
    # correction small where the likelihood provides little evidence.
    prior=bank()[1][ops]
    objective=objective+.012*torch.square(out-prior).mean()
    return objective,pred,y,n,links


def metrics(data,out,y,n,links,stats):
    cursor=0
    for case,width in zip(data,n.tolist(),strict=True):
        v=out[cursor:cursor+width,0]
        u=y[cursor:cursor+width,0]
        i,j=torch.triu_indices(width,width,1)
        actual=u[i]-u[j]
        given=v[i]-v[j]
        counts=case.sizes[:,0]
        best=u.min()
        stats.update(n=1,pairs=int((actual!=0).sum()),correct=int((actual*given>0).sum()),
              gate_correct=int((actual*(counts[i]-counts[j])>0).sum()),attempts=width,
              chosen=float(u[v.argmin()]/best-1.),gate=float(u[counts.argmin()]/best-1.),
              error=float((actual-given).abs().mean()))
        cursor+=width
    if len(links):
        known=square(y,links)[:,0]
        found=square(out,links)[:,0]
        stats.update(squares=int((known.abs()>.001).sum()),
                 same=int(((known*found>0)&(known.abs()>.001)).sum()),square_error=float((known-found).abs().sum()))


def epoch(model,opt,rows,a,i):
    t=cpu()
    model.train(opt is not None)
    order=list(rows)
    if opt:random.Random(a.seed*931+i).shuffle(order)
    full=Counter()
    objective=0
    with torch.set_grad_enabled(opt is not None):
        for j in range(0,len(order),a.batch):
            group=order[j:j+a.batch]
            if opt:opt.zero_grad(set_to_none=True)
            loss,out,truth,n,links=forward(model,group,a.method if opt else 'joint',a)
            objective+=len(group)*loss.item()
            if opt:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
            else:metrics(group,out,truth,n,links,full)
    return dict(loss=objective/len(rows),metrics=dict(full),cpu=cpu()-t)


def scores(q):
    z=Counter(q['metrics'])
    return [round(v,4) for v in (q['loss'],z['correct']/max(1,z['pairs']),z['gate_correct']/max(1,z['pairs']),
              z['same']/max(1,z['squares']),100*z['chosen']/z['n'],100*z['gate']/z['n'])]


def fit(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t=cpu()
    wall=time.monotonic()
    train,valid,stamp=examples(a)
    cfg=dict(source=stamp,engine=code(),**{k:v for k,v in vars(a).items()
                                          if k not in ('db','book','out','stop')})
    net=Intervals(a.hidden,a.rank,a.kind)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.012)
    a.out.mkdir(exist_ok=True,parents=True)
    path=a.out/'resume.pt'
    log=[]
    if path.exists():
        q=torch.load(path,weights_only=True,map_location='cpu')
        require(q['cfg']==cfg,'wrong training source')
        net.load_state_dict(q['net'])
        opt.load_state_dict(q['opt'])
        torch.random.set_rng_state(q['rng'])
        log=q['log']
    else:save(net,a.out/'initial.safetensors',cfg)
    stats=dict(train=len(train),validation=len(valid),total=sum(t.size(0) for t in
            (x.instructions for x in train)),steps=sum(x.instructions.numel() for x in train),
            params=sum(p.numel() for p in net.parameters()))
    print('start',a.kind,a.method,stats,len(log),stamp,flush=True)
    for i in range(len(log),a.epochs):
        for group in opt.param_groups:group['lr']=a.lr*(.1+.9*math.cos(.5*i*math.pi/a.epochs)**2)
        tr=epoch(net,opt,train,a,i)
        dev=epoch(net,None,valid,a,i)
        log.append(dict(epoch=i,train=tr,validation=dev))
        print(i,round(tr['loss'],4),scores(dev),round(tr['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=path.with_suffix('.partial')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),cfg=cfg,log=log,
                     rng=torch.random.get_rng_state()),tmp)
        tmp.replace(path)
        if i+1==a.stop:return
    for n in ('last','int8'):save(net,a.out/(n+'.safetensors'),cfg,n=='int8')
    checks={}
    for n in ('initial','last','int8'):
        f=a.out/(n+'.safetensors')
        model,rec=restore(f)
        require(rec['meta']==cfg,'export metadata')
        q=epoch(model,None,valid,a,a.epochs)
        checks[n]=dict(sha=sha(f.read_bytes()),test=q)
        print(n,scores(q),flush=True)
    write(a.out/'metrics.json',dict(stamp=cfg,log=log,performance=checks,stats=stats,
          cpu=cpu()-t,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','db','out'):p.add_argument(key,type=Path)
    p.add_argument('--kind',choices=('full','fixed','topology','blind'),default='full')
    p.add_argument('--method',choices=('joint','no-interaction','shuffled','proxy'),default='joint')
    for k,v in dict(end=384,seed=1933,hidden=64,rank=16,batch=16,epochs=32,lr=.002,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
