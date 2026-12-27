"""Fit consequences of circuit construction on calibrated intervention data.

A training observation is a complete matched group, never an isolated
circuit. No processor source or transfer-family measurement is used.
Routed outcomes are allowed only inside a fixed training prefix.
"""
from potential import (Space,Programs,Potential,live_program,export,restore,torch,F,nn,
                       ints,np,long,sha,code as model,require,Path,add,inflate)
from channels import (connect,verify,config,header,spec,load,raw,unpack,
                      Counter,math,json,argparse,resource,time)
from squares import (mapped,approved,route_code,environment,specification,db_open,validate,
                     code as outcomes,zlib,square)
from interventions import edits
from train import batches,write,code as shared
from itertools import combinations
import random


def code():
    return sha(Path(__file__).read_bytes()+(model()+outcomes()+shared()).encode())


def group(rec,item,layout=None,measure='mapped'):
    f=inflate(rec)
    positions={}
    seen_graphs={}
    measured=[]
    proxy=[]
    sites=[]
    require(item['parent']==rec['parent'],'unexpected circuit')
    for name,record in item['arms'].items():
        h=record['digest']
        value=mapped(item['measurements'][h])
        if layout:
            field='physical' if measure=='routed' else 'result_impl'
            q=layout.get(h,{})
            if not q:continue
            value=mapped(q[field]) if approved(q) else None
        if value is None:continue
        p=edits(rec,record)
        live=live_program(f,p)
        # Two recipes can lower to identical graphs, but retain their
        # distinct active programs for the interaction identities.
        tag=tuple(live[0])
        if tag in seen_graphs:
            where=positions[name]=seen_graphs[tag]
            require(measured[where]==value and abs(proxy[where]-.266*record['price'])<1.e-6,
                    'ambiguous labels')
            continue
        positions[name]=seen_graphs[tag]=len(measured)
        sites.append(live)
        measured.append(value)
        proxy.append(.266*record['price'])
    if not ('local' in positions and len(set(positions.values()))>=2):return None
    blocks=[]
    for name in ('rise','flat'):
        keys=['local',name+'1',name+'2',name+'12']
        if all(k in positions for k in keys):
            require(square(item,name) is not None,'invalid record')
            blocks.append([positions[k] for k in keys])
    return dict(rec,sites=sites,values=np.array(measured,np.float32),positions=positions,
                proxy=np.array(proxy,np.float32),blocks=blocks)


def read_group(book,d,features,db,part,j,stamp,layout=None,label='mapped'):
    row=book['parts'][part][j]
    key=(part,j,row['digest'])
    query='select report,arrays from sample where fold=? and idx=? and parent=?'
    src=d.execute(query,key).fetchone()
    extra=features.execute(query,key).fetchone()
    obs=db.execute('select item from attempts where fold=? and idx=? and parent=?',key).fetchone()
    require(src and extra and obs,'incomplete group '+part+' '+str(j))
    stamp.append([*key,*[sha(v) if v else None for v in (*src,*extra,*obs)]])
    if not src[1]:
        require(not extra[1],'inconsistent chart skip')
        return None
    info=json.loads(extra[0])
    item=json.loads(zlib.decompress(obs[0]))
    require(info['signature']==item['chart']==json.loads(src[0])['chart'] and
        item['anchor']==row['hash'] and info['base']==sha(src[1]),'mismatched chart')
    rec={**unpack(src[1]),**unpack(extra[1]),'parent':row['digest'],'family':row['family']}
    routes=None
    if layout:
        require(part=='train' and j<96,'layout split')
        names=['local','rise1','rise2','rise12']
        if any(k not in item['arms'] for k in names):return None
        routes={}
        for name in names:
            h=item['arms'][name]['digest']
            record=layout.execute('select payload from vertices where parent=? and graph=? and trial=0',
                       (row['digest'],h)).fetchone()
            require(record,'unfinished layout '+str(j))
            stamp.append([row['digest'],h,sha(record[0])])
            r=json.loads(zlib.decompress(record[0]))
            require(r['graph']==h and r['source']==row['hash'],'different program')
            routes[h]=r
    return group(rec,item,routes,label)


def examples(a):
    book=load(a.book)
    d=connect(a.data)
    verify(d,spec(book))
    channels=connect(a.features)
    verify(channels,header(book))
    db=db_open(a.interventions)
    cfg=specification(book,a)
    validate(db,cfg)
    layout=None
    if a.measure!='mapped':
        require(a.platform and a.layout and a.limit<=96,'layout protocol')
        layout=db_open(a.layout)
        validate(layout,dict(protocol=cfg,platform=environment(a.platform),code=route_code()))
    groups=[]
    for part,limit in [('train',a.limit),('selection',a.valid)]:
        group=[]
        stamp=[]
        for j in range(limit):
            r=read_group(book,d,channels,db,part,j,stamp,layout if part=='train' else None,a.measure)
            if r:group.append(r)
        require(len(group)>=4,'too few measured alternatives')
        groups.append((group,sha(raw(stamp))))
    for handle in (d,channels,db,layout):
        if handle:handle.close()
    return groups


def target(r,mode):
    if mode=='proxy':return r['proxy']
    if mode=='shuffled':
        rng=np.random.default_rng(int(r['parent'][:12],16))
        return rng.permutation(r['values'])
    return r['values']


def design_loss(values,row,mode):
    labels=torch.from_numpy(target(row,mode))
    ids=long(np.array(list(combinations(range(len(labels)),2))).T)
    a,b=ids
    truth=labels[a]-labels[b]
    delta=values[a]-values[b]
    # Fit within-circuit contrasts. A smaller absolute calibration
    # term constrains the offset, which is irrelevant for extraction.
    scale=(.24*labels.mean().sqrt()).clamp(min=.5)
    diff=(delta-truth)/scale
    absolute=(values-labels)/(scale*2.)
    within=F.smooth_l1_loss(diff,torch.zeros_like(diff))
    rank=(F.softplus(-1.9*truth.sign()*delta/scale)*(truth.abs()/scale).clamp(max=1.)).mean()
    calibration=F.smooth_l1_loss(absolute,torch.zeros_like(absolute))
    if mode=='absolute':return calibration
    if mode=='imitate':
        i=row['positions']['local']
        return -F.log_softmax(-values/scale,0)[i]+.15*F.smooth_l1_loss(
                (values-torch.from_numpy(row['proxy']))/scale,torch.zeros_like(values))
    base=.28*calibration+.55*within+.45*rank
    if mode=='differences' or not row['blocks']:return base
    q=long(np.array(row['blocks']))
    err=values-labels
    x,y,z,w=err[q].unbind(1)
    residual=(w-z-y+x)/scale
    interaction=F.smooth_l1_loss(residual,torch.zeros_like(residual))
    return base+.30*interaction


def diagnostics(stats,row,values):
    q=row['values']
    ids=np.triu_indices(len(q),1)
    x,y=ids
    pred=values[x]-values[y]
    target=q[x]-q[y]
    a=row['positions']['local']
    k=int(values.argmin())
    p=int(row['proxy'].argmin())
    pool=q.min()
    stats.update(n=1,programs=len(q),local=float(q[a]),proxy=float(q[p]),pred=float(q[k]),
                 best=float(pool),regret=float(q[k]/pool-1.),saving=float(1.-q[k]/q[a]),
                 win=int(q[k]<q[a]),loss=int(q[k]>q[a]),ties=int(q[k]==q[a]),optimal=int(q[k]==pool),
                 mae=float(np.mean(np.abs(q-values))),pairs=int((target!=0).sum()),
                 signs=int(((pred*target)>0).sum()),blocks=len(row['blocks']))
    for i,j,l,m in row['blocks']:
        def change(r):return float(r[m])-float(r[l])-float(r[j])+float(r[i])
        mu,nu=change(q),change(values)
        if abs(mu)>1.e-4:
            stats.update(interaction=1,correct=int(mu*nu>0))
        stats.update(error=abs(mu-nu))


def epoch(net,opt,rows,j,a):
    stats=Counter()
    total=0.
    train=opt is not None
    net.train(train)
    for sub in batches(rows,j,a,train):
        space=Space(sub)
        all_programs=Programs(space,sub)
        if train:opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            energy=net(space)
            estimate=all_programs.evaluate(energy)
            require(bool(torch.isfinite(estimate).all() and (estimate>0).all()),'charge error')
            groups=torch.split(estimate,[len(r['values']) for r in sub])
            losses=[design_loss(pred,r,a.loss) for pred,r in zip(groups,sub,strict=True)]
            loss=torch.stack(losses).mean()
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        total+=float(loss.detach())*len(sub)
        for r,z in zip(sub,groups,strict=True):diagnostics(stats,r,z.detach().numpy())
        stats.update(equations=space.m,inputs=space.e)
    return dict(stats,objective=total/len(rows),relative=stats['regret']/len(rows),
                sign=stats['signs']/max(1,stats['pairs']),
                curvature=stats['correct']/max(1,stats['interaction']))


def report(x):
    return [round(x[k],4) for k in ('objective','sign','curvature','relative','local','pred','best')]


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tick=time.process_time()
    start=time.monotonic()
    (fit,ft),(valid,vt)=examples(a)
    if a.initial:
        net,meta=restore(a.initial)
        require(meta['precision']=='float32','cannot train int8 deployment')
        require(meta['meta']['cfg']['validation']==vt,'changed selection')
        require(net.config==dict(width=a.width,depth=a.depth,rank=a.rank,coupled=not a.independent),
                'warm-start network mismatch')
    else:net=Potential(a.width,a.depth,a.rank,not a.independent)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.015,foreach=False)
    exclude={'book','data','features','out','stop','interventions','platform','layout','initial'}
    cfg={k:v for k,v in vars(a).items() if k not in exclude}
    cfg.update(initial=sha(a.initial.read_bytes()) if a.initial else None,version=code(),
               training=ft,validation=vt,n_train=len(fit),n_valid=len(valid),
               parameters=sum(p.numel() for p in net.parameters()),
               n_observed=sum(len(r['sites']) for r in fit),
               n_groups=sum(len(r['blocks']) for r in fit))
    key=sha(raw(cfg))
    print('run',key,a.loss,a.measure,cfg['parameters'],len(fit),len(valid),cfg['n_observed'],
          cfg['n_groups'],flush=True)
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    save=out/'resume.pt'
    path=out/'scores.json'
    logs=[]
    if save.is_file():
        snap=torch.load(save,map_location='cpu',weights_only=True)
        require(snap['identity']==key,'changed training protocol')
        net.load_state_dict(snap['weights'])
        opt.load_state_dict(snap['optimizer'])
        logs=snap['logs']
    else:
        export(net,out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for j in range(len(logs),a.epochs):
        for group in opt.param_groups:
            group['lr']=a.lr*(.15+.85*math.cos(.5*math.pi*j/a.epochs)**2)
        update=epoch(net,opt,fit,j,a)
        test=epoch(net,None,valid,j,a)
        entry=dict(train=update,valid=test,cpu=time.process_time()-tick,wall=time.monotonic()-start,
                   peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
        logs.append(entry)
        tmp=save.with_suffix('.partial')
        torch.save(dict(weights=net.state_dict(),optimizer=opt.state_dict(),identity=key,logs=logs),tmp)
        tmp.replace(save)
        write(path,dict(cfg=cfg,logs=logs))
        print('epoch',j,round(update['objective'],4),report(test),round(entry['cpu'],2),entry['peak_kib'],
              flush=True)
        tick=time.process_time()
        start=time.monotonic()
        if a.stop and j+1==a.stop:break
    if len(logs)==a.epochs:
        # Fixed last epoch in every arm, including the permutation and
        # proxy controls. No retuning against validation measurements.
        for label in ('last','int8'):
            export(net,out/(label+'.safetensors'),dict(cfg=cfg,epoch=a.epochs-1),label=='int8')
        held={}
        for label in ('initial','last','int8'):
            weight=out/(label+'.safetensors')
            model_,meta=restore(weight)
            require(meta['meta']['cfg']==cfg,'export protocol')
            q=epoch(model_,None,valid,a.epochs-1,a)
            if label=='last':require(q==logs[-1]['valid'],'changed export')
            held[label]=dict(result=q,sha256=sha(weight.read_bytes()))
        write(path,dict(cfg=cfg,logs=logs,checkpoints=held,audit_cpu=time.process_time()-tick,
                        audit_wall=time.monotonic()-start))
        print('final',{k:report(v['result']) for k,v in held.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','features','interventions','out'):p.add_argument(k,type=Path)
    for k in ('layout','platform','initial'):p.add_argument('--'+k,type=Path)
    p.add_argument('--measure',choices=['mapped','routed','remapped'],default='mapped')
    p.add_argument('--loss',choices=['full','absolute','differences','shuffled','proxy','imitate'],
                   default='full')
    p.add_argument('--independent',action='store_true')
    p.add_argument('--lr',type=float,default=.0015)
    for k,v in dict(seed=421,batch=16,arcs=14000,width=40,depth=1,rank=6,limit=1511,
             valid=138,epochs=16,stop=0,first=32,second=512).items():
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(4<=a.limit<=1511 and 4<=a.valid<=138 and 0<a.lr<1. and 1<=a.epochs<=100,'configuration')
    train(a)

