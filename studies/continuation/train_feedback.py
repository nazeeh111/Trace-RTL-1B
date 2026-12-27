"""Train on forced-action outcomes and compare to the same teacher menus."""
from counterpolicy import (check,torch,sha,Value,save,restore,outcome,objective,MODES,
                           code as architecture,PRE,Counter,np,Path)
from feedback_bank import (population,load_blocks,encode,code as feedback_code,
                           argparse,hashlib,resource,time,sqlite3,json)
from package import sha as file_sha
import math


def code():
    return sha(Path(__file__).read_bytes()+(architecture()+feedback_code()).encode())


def get_data(path,groups,meta,*,partial=False):
    h=hashlib.sha256()
    rows=[]
    seen=set()
    gen=load_blocks(path,groups,meta)
    for n,i,cases,data,stamp in gen:
        check(not seen.intersection(row[4] for row in cases),'duplicate key')
        seen.update(row[4] for row in cases)
        h.update(stamp.encode())
        rows.append(data)
        if partial and len(rows)>=partial:break
    gen.close()
    x,k,p,t,v=[torch.from_numpy(np.concatenate(field,axis=0)) for field in zip(*rows,strict=True)]
    q=(k>=0).any(1)
    check(len(x)==len(seen) and ((k>=0)==(p>=0)).all(),'positions')
    train,valid=[torch.where(q&(v==split))[0] for split in (0,1)]
    check(len(train) and len(valid),'split')
    return (x,p.long(),t),train,valid,dict(digest=h.hexdigest(),total=len(seen),fit=len(train),
                                         valid=len(valid),empty=int((~q).sum()))


def batches(ids,block,epoch=None):
    if epoch is not None:
        ids=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(epoch))]
    yield from ids.split(block)


def standardize(net,source,training):
    s=torch.zeros_like(net.mu,dtype=torch.float64)
    sumsq=torch.zeros_like(s)
    denom=0
    for ids in batches(training,256):
        x,p,t=source
        z=x[ids][p[ids]>=0].double()
        denom+=len(z)
        s+=z.sum(0)
        sumsq+=z.square().sum(0)
    mean=s/denom
    net.mu.copy_(mean)
    net.std.copy_((sumsq/denom-mean.square()).clamp_min(.01).sqrt())


def labels(source,fit,mode,seed):
    x,p,t=source
    if mode=='permute':
        # Same per-parent solution rates, cost support and gradient steps.
        p=p.clone()
        rng=torch.Generator().manual_seed(137*seed+11)
        for ids in batches(fit,256):
            z=p[ids]
            active=z>=0
            first=torch.rand(z.size(),generator=rng).masked_fill(~active,2.).argsort(1)
            p[ids]=z.gather(1,first)
            check(((p[ids]>=0)==active).all(),'non-prefix menu')
    elif mode=='distance':
        p=p.clone()
        for ids in batches(fit,256):
            obs=x[ids].float()
            length=obs[:,:,PRE+3+13]
            # Only the predicted child depth and the first gate class.
            z=(length*4+obs[:,:,18+72+9]*3).round().long().clamp(0,254)
            p[ids]=z.masked_fill(p[ids]<0,-1)
    else:check(mode in ('outcome','teacher','combined'),'mode')
    return x,p,t


def summarize(score,p,t):
    good,winner,regret=outcome(p)
    col=score.argmax(1)
    row=torch.arange(len(p))
    chosen=good[row,col]
    hit=winner[row,col]
    direct=(p[:,0]<255)&(p[:,0]>=0)
    active=good.any(1)
    valid=chosen&direct
    value=p[row,col]
    gap=value-p[:,0]
    diff=regret[row,col]
    return Counter(states=len(p),exposed=int(active.sum()),available=int(t.any(1).sum()),
        chosen=int(chosen.sum()),optimal=int(hit.sum()),teacher=int(t[row,col].sum()),
        candidates=int((p>=0).sum()),charge=int(value[chosen].sum()),
        misses=int((active&~chosen).sum()),regret=int(diff[chosen].sum()),
        wins=int((valid&(gap<0)).sum()),losses=int((valid&(gap>0)).sum()),
        rescued=int((~direct&chosen).sum()),broken=int((direct&~chosen).sum()),
        cost_change=int(gap[valid].sum()),switched=int((col!=0).sum()))


@torch.inference_mode()
def evaluate(net,source,ids):
    if net is not None:net.eval()
    result=Counter()
    for chosen in batches(ids,128):
        x,p,t=[v[chosen] for v in source]
        active=p>=0
        if net is None:score=-torch.arange(p.shape[1]).expand(len(x),-1)
        else:score=net(x.float(),active)[0]
        check(torch.isfinite(score).all(),'invalid output')
        result.update(summarize(score,p,t))
    check(result['states']==len(ids) and result['exposed']>0,'evaluation coverage')
    result['risk']=int(result['regret']+18*result['misses'])
    return dict(result)


def export(path,obj):
    temp=path.with_suffix('.part')
    temp.write_bytes(encode(obj))
    temp.replace(path)


def fit(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    wall=time.monotonic()
    check(0<=a.until<=a.epochs and a.epochs>0 and 1<=a.batch<=1024 and a.partial>=0,'recipe')
    groups,meta=population(a.data,a.oracle,a.limit)
    source,train,valid,sub=get_data(a.cases,groups,meta,partial=a.partial)
    del groups
    db=sqlite3.connect('file:'+str(a.cases.resolve())+'?mode=ro',uri=True)
    identity=json.loads(db.execute('select config from settings').fetchone()[0])
    db.close()
    params={k:getattr(a,k) for k in ('epochs','rate','batch','mode','rounds','width','seed','treatment','partial')}
    cfg=dict(algorithm=code(),corpus=identity,panel=sub,**params)
    data=labels(source,train,a.treatment,a.seed)
    a.out.mkdir(exist_ok=True,parents=True)
    def path(n):return a.out/(n+'.safetensors')
    cp=a.out/'resume.pt'
    net=Value(a.width,a.rounds,a.mode)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.006)
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        check(cfg==state['cfg'],'checkpoint mismatch')
        net.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['opt'])
        log=state['report']
        check(log['initial']==file_sha(path('initial')),'initial hash')
        if file_sha(path('best'))!=log['best']:
            # The last update may have reached disk only halfway.
            prior=Value(a.width,a.rounds,a.mode)
            prior.load_state_dict(state['champion'])
            check(save(path('best'),prior,dict(config=cfg,step=log['step']))==log['best'],'best restore')
        best=state['champion']
        u,v=log['cpu'],log['wall']
    else:
        standardize(net,source,train)
        base=evaluate(None,source,valid)
        log=dict(config=cfg,parameters=sum(p.numel() for p in net.parameters()),reference=base,
                 initial=save(path('initial'),net,dict(config=cfg,step=0)),history=[],gpu_seconds=0)
        u=v=0.
    print('population',sub,'greedy',log['reference'],flush=True)
    for epoch in range(len(log['history'])+1,a.epochs+1):
        net.train()
        factor=.1+.9*(1+math.cos(math.pi*(epoch-1)/a.epochs))/2
        for g in optimizer.param_groups:g['lr']=a.rate*factor
        loss=0.
        for idx in batches(train,a.batch,a.seed*1777+epoch):
            x,p,t=[v[idx] for v in data]
            optimizer.zero_grad(set_to_none=True)
            err=objective(net,x.float(),p,t,a.treatment)
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            loss+=float(err.detach())*len(x)
        stats=evaluate(net,source,valid)
        key=[stats['risk'],-stats['optimal'],-stats['teacher']]
        if 'key' not in log or key<log['key']:
            log.update(key=key,step=epoch,best=save(path('best'),net,dict(config=cfg,step=epoch)))
            best={k:v.detach().clone() for k,v in net.state_dict().items()}
        log['history'].append(dict(epoch=epoch,loss=loss/len(train),development=stats))
        log.update(cpu=u+time.process_time()-start,wall=v+time.monotonic()-wall)
        tmp=cp.with_suffix('.partial')
        torch.save(dict(cfg=cfg,model=net.state_dict(),opt=optimizer.state_dict(),champion=best,report=log),tmp)
        tmp.replace(cp)
        print(epoch,key,stats['wins'],stats['losses'],round(log['cpu'],3),flush=True)
        if epoch==a.until:return
    log['final']=save(path('final'),net,dict(config=cfg,step=a.epochs))
    chosen,info=restore(path('best'))
    check(evaluate(chosen,source,valid)==log['history'][log['step']-1]['development'],'export')
    log['int8']=save(path('int8'),chosen,info['meta'],True)
    q,header=restore(path('int8'))
    log['quantized']=evaluate(q,source,valid)
    log.update(cpu=u+time.process_time()-start,wall=v+time.monotonic()-wall,
               rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    export(a.out/'report.json',log)
    print('selected',log['step'],log['best'],log['quantized'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','oracle','cases','out'):parser.add_argument(key,type=Path)
    parser.add_argument('--mode',choices=MODES,default='joint')
    parser.add_argument('--treatment',choices=('outcome','combined','teacher','distance','permute'),default='outcome')
    for key,v in dict(limit=61976,epochs=14,rate=.002,batch=128,seed=757,width=64,
                      rounds=2,partial=0,until=0).items():
        parser.add_argument('--'+key,type=type(v),default=v)
    fit(parser.parse_args())
