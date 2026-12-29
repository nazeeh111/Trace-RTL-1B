"""Fit counterfactual scores on measured alternatives of the same function."""
from energy import (Alphabet,library,arm,static,sha,raw,require,cpu,time,resource,random,math,
       Counter,parents,np,stamp,fetch,db_open,zlib,json,argparse,Relation,restore,Path,choices,
       specification,describe,colors,torch,nn,F,Field,save,load,total,code as architecture)
from assignments import code as generator
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


def links(edges):
    n=edges.shape[1]
    a,b=np.where(np.ones((n,n),dtype=bool)^np.eye(n,dtype=bool))
    return np.stack((a,b)),edges[:,a,b].T


def sample(q,r,lib,limit):
    m=q['meta']
    require(q['seal']==sha(raw(m)) and q['parent']==r['digest'] and arm(r)==m['style'],'source identity')
    w=r['width']
    model=Alphabet(Relation(restore(r),m['style']),lib)
    x,e,g=specification(model,w)
    edge,coef=links(e)
    answer=[]
    seen={}
    ids={}
    entries=m['mapped']
    for tag,y in entries.items():
        if not tag.isdecimal():continue
        s=q['metrics'][y['graph']]
        if 'area' not in s:continue
        j=int(tag)
        design=y['design']
        table=y['table']
        require(y==m['options'][j] and len(table)==len(x),'source index')
        # Check the color support and decode all selected words. Bind the
        # score to the same graph that was presented to the mapper.
        valid=choices(model,design)
        require(all(u in v for u,v in zip(table,valid,strict=True)),'invalid coloring')
        b=model.lower(design,table)
        require(sha(raw([b.cols,b.initial,b.terminal,b.gate,b.enable]))==y['seal'],'wrong program')
        require(sha(b.graph(w,'bk').binary())==y['graph'],'wrong graph')
        if y['graph'] in seen:continue
        seen[y['graph']]=j
        label=tuple(design)
        ids.setdefault(label,len(ids))
        # Costs per data bit with a continuous penalty for violated timing.
        c=s['area']*(1+max(0.,-s['slack'])*limit)
        answer.append((x,describe(model,design,g),colors(model,design,table),
                       edge,coef,c/w,y['score'][0]/w,y['price'],ids[label],s['slack']))
    return answer


def rows(a):
    book=parents(a.book)
    lib=library()
    d=db_open(a.source)
    h=json.loads(d.execute('select config from header').fetchone()[0])
    require(h['engine']==generator() and h['file']==sha(raw(book)) and h['technology']==stamp(),'configuration')
    train,dev=[],[]
    sig=[]
    for j in range(a.start,a.end):
        r=book['parts']['train'][j]
        q=fetch(d,(r['digest'],'train',j))
        require(q,'missing row '+str(j))
        seq=sample(q,r,lib,a.late)
        require(len(seq)>=2,'insufficient support')
        hold=int(r['digest'][:12],16)%6==1
        sig.append((r['digest'],q['seal'],[v[5:] for v in seq],hold))
        (dev if hold else train).append(seq)
    require(train and dev,'internal split')
    return train,dev,sha(raw([sig,h]))


def graph_input(programs):
    xs,z,c,edge,coef=zip(*(i[:5] for i in programs))
    counts=np.array([len(t) for t in c])
    offsets=np.cumsum(counts)-counts
    edges=np.concatenate([p+u for p,u in zip(edge,offsets)],axis=1)
    ids=np.repeat(np.arange(len(xs)),counts)
    return (torch.from_numpy(np.concatenate(xs)),torch.tensor(z,dtype=torch.float32),
            torch.tensor([t for q in c for t in q],dtype=torch.float32),torch.from_numpy(edges),
            torch.from_numpy(np.concatenate(coef)),torch.from_numpy(ids))


def group(rows):
    programs=[item for r in rows for item in r]
    lengths=torch.tensor([len(t) for t in rows])
    ids=torch.repeat_interleave(torch.arange(len(rows)),lengths)
    cost,proxy,price,keys,slack=zip(*(v[5:] for v in programs))
    same=ids[:,None]==ids[None,:]
    keys=torch.tensor(keys)
    return (graph_input(programs),torch.tensor(cost),same,same&(keys[:,None]==keys[None,:]),
             torch.tensor(proxy),torch.tensor(price),lengths,torch.tensor(slack))


def objective(out,y,same,mask,a):
    s=out[:,None]-out
    t=y[:,None]-y
    pairs=same.triu(1)
    direct=F.smooth_l1_loss(s[pairs],t[pairs],beta=.4)
    cmp=mask.triu(1)
    local=direct.new_zeros(())
    if cmp.any():local=F.smooth_l1_loss(s[cmp],t[cmp],beta=.2)
    weight=t.abs().clamp(.1,1.)
    rank=(F.softplus(-s[pairs]*t[pairs].sign()/.35)*weight[pairs]).mean()
    return direct+.4*rank+a.conditional*local


def statistics(out,pack,z):
    _,y,same,mask,proxy,price,lengths,slack=pack
    p=0
    for count in lengths.tolist():
        a=slice(p,p+count)
        optimum=y[a].min()
        z.update(groups=1,items=count,late=int((slack[a]<0).sum()))
        for name,v in [('net',out),('price',price),('proxy',proxy)]:
            j=v[a].argmin()
            cost=y[a][j]
            z[name+'.hit']+=int(cost==optimum)
            z[name+'.gap']+=100*float(cost/optimum-1)
        p+=count
    truth=y[:,None]-y
    for name,m in (('pairs',same),('assignment',mask)):
        valid=m.triu(1)&(truth!=0)
        z[name]+=int(valid.sum())
        z[name+'.right']+=int((((out[:,None]-out)*truth>0)&valid).sum())


def epoch(model,opt,data,a,i):
    start=cpu()
    order=data.copy()
    model.train(opt is not None)
    if opt:random.Random(a.seed+i*179).shuffle(order)
    meter=Counter()
    loss=0.
    with torch.set_grad_enabled(opt is not None):
        for j in range(0,len(order),a.batch):
            items=order[j:j+a.batch]
            pack=group(items)
            out=model(*pack[0])
            if opt is not None and a.shuffle:
                out=out[torch.cat([torch.randperm(len(x))+sum(map(len,items[:k])) for k,x in enumerate(items)])]
            v=objective(out,*pack[1:4],a)
            require(bool(torch.isfinite(v)),'not finite')
            loss+=v.item()*len(items)
            if opt:
                opt.zero_grad(set_to_none=True)
                v.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            else:statistics(out,pack,meter)
    return dict(cpu=cpu()-start,loss=loss/len(order),stats=dict(meter))


def display(info):
    z=info['stats']
    return [round(info['loss'],4)]+[round(z[k+'.gap']/z['groups'],3) for k in ('net','proxy','price')]+[
                 round(z[k+'.right']/max(1,z[k]),4) for k in ('pairs','assignment')]+[z['net.hit']]


def fit(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    wall=time.monotonic()
    tr,dev,sig=rows(a)
    net=Field(a.width,a.rank,a.method)
    n=sum(p.numel() for p in net.parameters())
    cfg=dict(engine=code(),dataset=sig,fit=len(tr),valid=len(dev),parameters=n,
             **{k:v for k,v in vars(a).items() if k not in ('book','source','out','stop')})
    print(sha(raw(cfg)),len(tr),len(dev),n,round(cpu()-t,3),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    a.out.mkdir(parents=True,exist_ok=True)
    f=a.out/'resume.pt'
    if f.exists():
        item=torch.load(f,map_location='cpu',weights_only=True)
        require(cfg==item['config'],'cannot resume')
        net.load_state_dict(item['model'])
        opt.load_state_dict(item['optimizer'])
        history=item['history']
        torch.set_rng_state(item['rng'])
    else:
        save(net,a.out/'initial.safetensors',cfg)
        history=[]
    for i in range(len(history),a.epochs):
        opt.param_groups[0]['lr']=a.lr*(.60+.40*math.cos(i*math.pi/a.epochs))
        trn=epoch(net,opt,tr,a,i)
        val=epoch(net,None,dev,a,i)
        history.append(dict(epoch=i,train=trn,valid=val))
        print(i,round(trn['loss'],4),display(val),round(trn['cpu'],3),flush=True)
        tmp=f.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                 history=history,config=cfg),tmp)
        tmp.replace(f)
        if i+1==a.stop:return
    report={}
    for k in ('initial','last','int8'):
        path=a.out/(k+'.safetensors')
        if k!='initial':save(net,path,cfg,k=='int8')
        candidate,meta=load(path)
        require(meta['meta']==cfg,'checkpoint')
        test=epoch(candidate,None,dev,a,a.epochs)
        report[k]=dict(sha=sha(path.read_bytes()),validation=test)
        print(k,display(test),flush=True)
    (a.out/'metrics.json').write_bytes(raw(dict(history=history,checks=report,config=cfg,last_cpu=cpu()-t,
        last_wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss))+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','source','out'):p.add_argument(k,type=Path)
    p.add_argument('--method',default='coupled',choices=['coupled','unary','noaddr','blind','support'])
    p.add_argument('--shuffle',action='store_true')
    for k,v in dict(width=56,rank=12,batch=6,epochs=36,start=1472,end=1504,
             seed=412,conditional=1.0,lr=.003,stop=0,late=.6).items():
        p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
