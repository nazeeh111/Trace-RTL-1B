"""Supervise a direct program generator with paired future consequences.

Each training example starts with an incumbent construction. A binary
edit can be studied in isolation or after minimizing over the other edit.
The same candidate set, labels, and initial parameters are used in each
pair of controlled fits. No update uses validation outcomes. The policy
does not see the edit pool, the incumbent or any measured cost at test.
"""
from train import (Batch,Policy,torch,F,nn,sha,raw,require,Path,softmax,signal,inflate,ints,
                   long,np,Counter,batches,assess,write,restore,save,time,resource,json,
                   math,argparse,code as policy)
from experiments import code as replay_protocol
from interventions import (edits,db_open,load,connect,unpack,verify,spec,stamp,specification,validate,zlib)
from routes import approved,code as route_code,environment
from squares import square,contrasts,mapped
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+(policy()+replay_protocol()+route_code()).encode())


def alternatives(item):
    if 'groups' in item:
        require(item['digest']==sha(raw({k:v['arms'] for k,v in item['groups'].items()})),'changed programs')
        return [(k,'rise',dict(arms=d['arms'],measurements=item['measurements']))
                for k,d in sorted(item['groups'].items())]
    return [('heuristic',key,item) for key in ('rise','flat')]


def intervention(rec,pack,label,group):
    f=inflate(rec)
    record=square(pack,label)
    if not record or not all(record['mapped']):return
    names=['local',label+'1',label+'2',label+'12']
    plans=[edits(rec,pack['arms'][key]) for key in names]
    a,b,c,d=plans
    i,=np.flatnonzero(a!=b)
    j,=np.flatnonzero(a!=c)
    require(b[i]==d[i] and c[j]==d[j] and i!=j,'invalid edits')
    for new in plans:f.plan(new)
    change=contrasts(record['mapped'])
    return dict(family=group,values=record['mapped'],proxy=[p*.266 for p in record['proxy']],
                actions=[[int(a[i]),int(b[i])],[int(a[j]),int(c[j])]],
                strict=change['strict'],weak=change['weak'],distinct=record['distinct'])


def profile(db,book,a):
    cfg=json.loads(db.execute('select config from header where idx=0').fetchone()[0])
    require(cfg['manifest']==sha(raw(book)) and cfg['technology']==stamp(),'changed trial')
    if 'nets' in cfg:
        require(not a.layout and cfg['version']==replay_protocol() and cfg['part']=='train' and
             a.start>=cfg['start'] and a.end<=cfg['end'],'self-generated split')
    else:validate(db,specification(book,a))
    return cfg


def read_data(a):
    book=load(a.book)
    encoded=connect(a.data)
    verify(encoded,spec(book))
    db=db_open(a.interventions)
    cfg=profile(db,book,a)
    routes=None
    if a.layout:
        require(a.end<=96 and a.platform,'wrong route split')
        routes=db_open(a.layout)
        validate(routes,dict(protocol=cfg,platform=environment(a.platform),code=route_code()))
    data=[]
    marks=[]
    totals=Counter()
    for part,start,end in [('train',a.start,a.end),('selection',0,138)]:
        dataset=[]
        for j in range(start,end):
            name=book['parts'][part][j]['digest']
            key=(part,j,name)
            x=encoded.execute('select report,arrays from sample where fold=? and idx=? and parent=?',key).fetchone()
            require(x,'missing features')
            marks.append([part,j,name,sha(x[0]),sha(x[1]) if x[1] else None])
            if not x[1]:continue
            rec=unpack(x[1])
            rec.update(parent=name,groups=[])
            if part=='train':
                q=db.execute('select item from attempts where fold=? and idx=? and parent=?',key).fetchone()
                require(q,'missing supervision '+str(j))
                item=json.loads(zlib.decompress(q[0]))
                require(item['parent']==name and item['anchor']==book['parts'][part][j]['hash'] and
                       item.get('signature',item.get('chart'))==json.loads(x[0])['chart'],'trial mismatch')
                frozen={}
                for role,label,pack in alternatives(item):
                    if routes:
                        if label!='rise' or 'rise12' not in pack['arms']:continue
                        costs={}
                        for k in ('local','rise1','rise2','rise12'):
                            h=pack['arms'][k]['digest']
                            res=routes.execute('select payload from vertices where parent=? and graph=? and trial=0',
                                              (name,h)).fetchone()
                            require(res,'unfinished layout')
                            r=json.loads(zlib.decompress(res[0]))
                            require(r['source']==item['anchor'] and r['graph']==h,'vertex mismatch')
                            costs[h]=r['physical'] if approved(r) else {}
                        pack=dict(arms=pack['arms'],measurements=costs)
                    group=intervention(rec,pack,label,role)
                    frozen[role+'-'+label]=group
                    if group and (not a.role or role in a.role):
                        rec['groups'].append(group)
                        totals.update(groups=1,unique=group['distinct']==4,strict=group['strict'],weak=group['weak'])
                marks[-1].append(sha(raw(frozen)))
                if not rec['groups']:continue
            dataset.append(rec)
        data.append(dataset)
    require(len(data[0])>3 and len(data[1])==138,'coverage')
    return *data,sha(raw(marks)),totals


def advantage(values,method):
    a,b,c,d=values
    if method=='now':return (a-b,a-c)
    if method=='average':return ((a+c-b-d)/2.,(a+b-c-d)/2.)
    return (min(a,c)-min(b,d),min(a,b)-min(c,d))


def comparisons(rows,method):
    triples=[]
    weights=[]
    offset=0
    for rec in rows:
        groups=rec['groups']
        rng=np.random.default_rng(int(rec['parent'][:12],16))
        for g in groups:
            area=g['proxy'] if method=='proxy' else g['values']
            if method=='shuffled':area=rng.permutation(area)
            gains=advantage(area,method)
            for (first,second),v in zip(g['actions'],gains,strict=True):
                if abs(v)<1.e-6:continue
                a,b=(first,second) if v>0. else (second,first)
                # Every parent is one unit of evidence. Use magnitude
                # without allowing large circuits to dominate.
                triples.append([offset+a,offset+b])
                weights.append(min(abs(v)/1.064,1.)/(2.*len(groups)*len(rows)))
        offset+=len(rec['local'])
    if not triples:return None
    i,j=long(np.array(triples)).T
    return i,j,torch.tensor(weights,dtype=torch.float32)


def epoch(net,opt,items,a,j):
    train=opt is not None
    net.train(train)
    stats=Counter()
    for rows in batches(items,j,a,train):
        b=Batch(rows)
        if train:opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            trace=net(b)
            z,_,fee=trace[-1]
            if train:
                p=softmax(z,b.parent,b.n)
                target=signal(b,rows,'intervention')
                prior=-(target*p.clamp(min=1.e-12).log()).sum()+.45*fee
                sample=comparisons(rows,a.mode)
                evidence=z.sum()*0.
                if sample and a.mode!='supervised':
                    x,y,w=sample
                    margin=z[y]-z[x]
                    evidence=(w*F.softplus(-.8*margin)).sum()
                    stats.update(labels=len(w),correct=int((margin>0).sum()))
                loss=prior+a.factor*evidence
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                stats.update(loss=float(loss.detach())*len(rows))
        assess(rows,b.decision(z.detach()),stats)
    return dict(stats)


def run(a):
    tick=time.process_time()
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    fit,validation,stamp_,totals=read_data(a)
    net,record=restore(a.initial)
    require(record['precision']=='float32','initial precision')
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('book','data','initial','interventions','stop',
         'layout','platform','out')}
    cfg.update(version=code(),layout=bool(a.layout),immediate_base=sha(a.initial.read_bytes()),
               n_train=len(fit),n_valid=len(validation),examples=stamp_,tasks=totals,
               parameters=sum(q.numel() for q in net.parameters()))
    key=sha(raw(cfg))
    print('task',key,a.mode,len(fit),dict(totals),flush=True)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    scores=out/'scores.json'
    resume=out/'state.pt'
    logs=[]
    if resume.exists():
        snap=torch.load(resume,map_location='cpu',weights_only=True)
        require(snap['key']==key,'training protocol changed')
        net.load_state_dict(snap['net'])
        opt.load_state_dict(snap['opt'])
        logs=snap['logs']
    for j in range(len(logs),a.epochs):
        for g in opt.param_groups:g['lr']=a.lr*(.2+.8*math.cos(.5*math.pi*j/a.epochs)**2)
        step=epoch(net,opt,fit,a,j)
        check=epoch(net,None,validation,a,j)
        rec=dict(train=step,valid=check,peak_kib=resource.getrusage(0).ru_maxrss,
                 cpu=time.process_time()-tick,wall=time.monotonic()-start,gpu_seconds=0)
        logs.append(rec)
        tmp=resume.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),logs=logs,key=key),tmp)
        tmp.replace(resume)
        write(scores,dict(cfg=cfg,logs=logs))
        print(j,round(step['loss']/len(fit),4),step.get('correct'),step.get('labels'),
              check['local'],check['model'],check['beats'],check['loses'],
              round(rec['cpu'],3),rec['peak_kib'],flush=True)
        tick=time.process_time()
        start=time.monotonic()
        if a.stop and j+1==a.stop:break
    if len(logs)==a.epochs:
        checkpoints={}
        for tag in ('last','int8'):
            path=out/(tag+'.safetensors')
            save(net,path,dict(cfg=cfg,epoch=a.epochs-1),tag=='int8')
            actor,meta=restore(path)
            require(meta['meta']['cfg']==cfg,'changed metadata')
            test=epoch(actor,None,validation,a,a.epochs-1)
            if tag=='last':require(test==logs[-1]['valid'],'invalid float recovery')
            checkpoints[tag]=dict(result=test,sha256=sha(path.read_bytes()))
        write(scores,dict(cfg=cfg,logs=logs,checkpoints=checkpoints,
             audit_cpu=time.process_time()-tick,audit_wall=time.monotonic()-start))
        print('result',{k:v['result']['model'] for k,v in checkpoints.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('book','data','interventions','initial','out'):p.add_argument(name,type=Path)
    for name in ('layout','platform'):p.add_argument('--'+name,type=Path)
    p.add_argument('--mode',choices=['supervised','now','future','average','proxy','shuffled'],default='future')
    p.add_argument('--role',nargs='+')
    p.add_argument('--factor',type=float,default=.45)
    p.add_argument('--lr',type=float,default=.0006)
    for name,n in dict(seed=953,start=0,end=384,first=32,second=512,batch=16,arcs=16000,epochs=8,stop=0).items():
        p.add_argument('--'+name,type=int,default=n)
    a=p.parse_args()
    require(0<=a.start<a.end<=1511 and 0<a.lr<=.1 and 0<=a.factor<=10 and
            0<a.epochs<=100 and 0<a.batch<=128,'bounds')
    run(a)
