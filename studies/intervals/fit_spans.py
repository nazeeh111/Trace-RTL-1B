"""Fit the union and timing model on measured tree interventions.

Use a whole donor as a statistical unit. All hypotheses about a donor
stay together through the split and the optimizer update. Labels from RTL
and isolated graph mapping remain two different instruments.
"""
from span_model import (Path,torch,nn,F,sha,raw,require,Bypass,dataclass,np,json,math,
    time,random,Counter,defaultdict,menu,Price,metric,round_plan,pack,Charges,save,
    load,analytic,code as model)
from collect_spans import db_open,code as collection,stamp,resource,argparse,zlib
from itertools import groupby


def code():return sha(Path(__file__).read_bytes()+model().encode())


@dataclass
class Lesson:
    parent:str
    trace:dict
    head:int
    trees:tuple
    y:torch.Tensor

    def address(self):
        return self.trees[0].n,self.trees[0].shape,self.head


def observe(r):
    for head,kind in enumerate(('metrics','rtl')):
        seen=set()
        rows=[]
        for _,choice in sorted(r['outputs'].items()):
            key=choice['graph']
            if key in seen:continue
            seen.add(key)
            if key not in r[kind]:continue
            d=r[kind][key]
            if 'area' not in d or 'slack' not in d:continue
            t=choice['tree']
            y=Bypass(tuple(t['jump']),t['shape'])
            rows.append((y,d['area'],2.-d['slack']))
        if len(rows)<2:continue
        values=torch.tensor([x[1:] for x in rows],dtype=torch.float64)
        require((values>0).all(),'invalid observation')
        yield Lesson(r['parent'],r['anchor'],head,tuple(x[0] for x in rows),values)


def dataset(a):
    db=db_open(a.data)
    cfg=json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['part']=='train' and cfg['code']==collection() and cfg['protocol']==stamp(),
            'foreign data')
    rows=db.execute('select idx,item from attempts where idx>=? and idx<? order by idx',
          (cfg['start'],cfg['start']+a.n)).fetchall()
    if not a.partial:require(len(rows)==a.n,'incomplete collection')
    groups=[[],[]]
    identity=[]
    for i,blob in rows:
        r=json.loads(zlib.decompress(blob))
        # Independent of outcomes and order of worker completion.
        q=(i-cfg['start'])%5==0
        labels=list(observe(r))
        identity.append((i,r['parent'],r['anchor'],r['outputs'],
                             [[t.head,t.y.tolist()] for t in labels],q))
        groups[int(q)].extend(labels)
    require(all(groups) and len({x[1] for x in identity})==len(rows),'partition')
    meta=dict(cfg=cfg,panel=sha(raw(identity)),parents=len(rows),instruments=[
       dict(rows=len(v),rtl=sum(int(x.head) for x in v),graphs=sum(len(x.trees) for x in v))
       for v in groups])
    return (*groups,meta)


def batches(data,rng,limit):
    groups=defaultdict(list)
    for item in data:groups[item.address()].append(item)
    blocks=[]
    for key,v in sorted(groups.items()):
        if rng:rng.shuffle(v)
        for i in range(0,len(v),limit):blocks.append((key,v[i:i+limit]))
    if rng:rng.shuffle(blocks)
    return blocks


def predictions(net,key,batch,separate=False):
    n,shape,head=key
    h=menu(n,shape)
    data=pack([f.trace for f in batch])
    charge=net(h,data,head) if net else analytic(h,data)
    sizes=[len(x.trees) for x in batch]
    rows=torch.repeat_interleave(torch.arange(len(batch)),torch.tensor(sizes))
    probs=h.table([t for x in batch for t in x.trees])
    v=torch.stack(charge.cut(rows).evaluate(h,probs,separate),1)
    require(torch.isfinite(v).all(),'unsafe prediction')
    return v.split(sizes)


def comparison(x,y):
    pairs=torch.triu_indices(len(x),len(x),1)
    a,b=pairs
    u,v=(x[a]-x[b]),(y[a]-y[b])
    return u,v


def loss(x,y,mode,rng):
    if mode=='shuffle':
        order=list(range(len(x)))
        rng.shuffle(order)
        y=y[order]
    diff=x.log()-y.log()
    absolute=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.06)
    if mode=='absolute':return absolute
    a,b=comparison(x.log(),y.log())
    weights=torch.tensor([1.,.52],dtype=x.dtype)
    ratio=F.smooth_l1_loss(a*weights,b*weights,beta=.032)
    useful=b.abs()>.003
    cls=(F.softplus(-b.sign()*a*weights*22.)*useful).mean()
    return absolute+2.8*ratio+.047*cls


def epoch(a,net,tr,j,opt):
    rng=random.Random(a.seed*101+j)
    net.train()
    total=Counter()
    for key,batch in batches(tr,rng,a.batch):
        opt.zero_grad(set_to_none=True)
        pred=predictions(net,key,batch,a.loss=='separate')
        result=torch.stack([loss(x,d.y,a.loss,rng) for x,d in zip(pred,batch,strict=True)]).mean()
        result.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        total.update(value=float(result.detach())*len(batch),parents=len(batch),
                       steps=1,gradient=norm)
    require(total['parents']==len(tr),'omitted case')
    return dict(total)


@torch.no_grad()
def metrics(net,data,separate=False):
    stats={}
    for key,batch in batches(data,None,8):
        z=stats.setdefault(str(key[2]),Counter())
        pred=predictions(net,key,batch,separate)
        for x,d in zip(pred,batch,strict=True):
            y=d.y
            u,v=comparison(x,y)
            take=v.abs()>.0001
            error=(x.log()-y.log()).abs()
            threshold=y[:,1]<=2
            ids=sorted(range(len(x)),key=lambda i:(x[i,1].item()>2.,x[i,0].item(),i))
            feasible=[float(y[i,0]) for i in ids if bool(threshold[i])]
            z.update(donors=1,graphs=len(x),area=float(error[:,0].sum()),
                   arrival=float(error[:,1].sum()),timing=float((x[:,1]-y[:,1]).abs().sum()),
                   rank_area=int(((u*v>0)&take)[:,0].sum()),area_pairs=int(take[:,0].sum()),
                   rank_time=int(((u*v>0)&take)[:,1].sum()),time_pairs=int(take[:,1].sum()))
            if feasible:
                best=min(feasible)
                for k in (1,3):
                    candidates=[float(y[i,0]) for i in ids[:k] if threshold[i]]
                    z.update({'miss'+str(k):int(not candidates),'hit'+str(k):int(best in candidates)})
                z.update(eligible=1)
    return {k:dict(v) for k,v in stats.items()}


def values(metrics):
    d=Counter(metrics['0'])
    n=d['graphs']
    return [round(y,6) for y in (d['area']/n,d['timing']/n,d['rank_area']/max(1,d['area_pairs']),
        d['rank_time']/max(1,d['time_pairs']),d['hit1']/max(1,d['eligible']),
        d['hit3']/max(1,d['eligible']))]


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tr,va,panel=dataset(a)
    cfg=dict(algorithm=code(),panel=panel,seed=a.seed,epochs=a.epochs,loss=a.loss,lr=a.lr,
              width=a.width,batch=a.batch,partial=a.partial)
    a.out.mkdir(exist_ok=True,parents=True)
    start=time.process_time()
    wall=time.monotonic()
    net=Charges(width=a.width)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.004,foreach=False)
    print('training',sha(raw(cfg)),sum(p.numel() for p in net.parameters()),panel['parents'],
          panel['instruments'],flush=True)
    best=None
    path=a.out/'state.pt'
    past=[]
    if path.exists():
        rec=torch.load(path,weights_only=True,map_location='cpu')
        require(cfg==rec['config'],'checkpoint identity')
        net.load_state_dict(rec['model'])
        opt.load_state_dict(rec['optimizer'])
        past,best=rec['history'],rec['best']
        print('resumed',len(past),flush=True)
    else:save(a.out/'initial.safetensors',net,dict(config=cfg,epoch=-1))
    for j in range(len(past),a.epochs):
        for par in opt.param_groups:
            par['lr']=a.lr*(.16+.84*math.cos(math.pi*j/(2*a.epochs))**2)
        stamp_=time.process_time()
        fit=epoch(a,net,tr,j,opt)
        valid=metrics(net.eval(),va,a.loss=='separate')
        v=values(valid)
        # Select by smooth calibration and paired rankings, never
        # evaluate the external cohort during fitting or selection.
        score=v[0]+.65*v[1]-.1*(v[2]+v[3])
        if best is None or score<best[0]:
            best=(score,j)
            meta=dict(config=cfg,epoch=j)
            save(a.out/'best.safetensors',net,meta)
            save(a.out/'int8.safetensors',net,meta,True)
        cost=time.process_time()-stamp_
        past.append(dict(epoch=j,fit=fit,validation=valid,cpu=cost,
                         peak=resource.getrusage(0).ru_maxrss))
        tmp=path.with_suffix('.tmp')
        torch.save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),
                    history=past,best=best),tmp)
        tmp.replace(path)
        print('epoch',j,v,best[1],round(cost,5),flush=True)
        if j+1==a.until:return
    x,meta=load(a.out/'int8.safetensors')
    y,source=load(a.out/'best.safetensors')
    require(meta['training']==source['training']==dict(config=cfg,epoch=best[1]),'checkpoint skew')
    final=dict(signed=metrics(x,va,a.loss=='separate'),selected=metrics(y,va,a.loss=='separate'),
               analytic=metrics(None,va))
    require(past[best[1]]['validation']==final['selected'],'different evaluation')
    elapsed=sum(h['cpu'] for h in past)
    meta=dict(config=cfg,best=best,history=past,training_cpu=elapsed,worker=time.process_time()-start,
               wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss,**final)
    (a.out/'metrics.json').write_bytes(raw(meta)+b'\n')
    for k,v in final.items():print(k,values(v),flush=True)
    print('selected',best[1],round(elapsed,4),meta['peak'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--loss',choices=('joint','shuffle','separate','absolute'),default='joint')
    for k,v in dict(seed=63045,n=256,epochs=36,width=32,batch=9,until=0,lr=.003).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--partial',action='store_true',help='local smoke test only')
    run(p.parse_args())
