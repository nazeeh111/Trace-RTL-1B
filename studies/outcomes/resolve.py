"""Distil interventions, including unsuccessful continuations, into a policy.

The outcomes come from holding all except the next forced action and
its consequences fixed. The search is bounded. A failed search is an
algorithm-specific outcome and carries no invented area target. Every
decision used by the learner is one of the evaluated alternatives.
"""
from branches import (Path,sys,torch,sha,raw,check,json,np,Counter,defaultdict,
          sqlite3,resource,argparse,os,freeze,read,cpu,code as experiment,restore,
          outcome,accelerated)
from premium import Head,export,QUANT,pairs,tensors,F,nn


ARMS=('recover','intervene','spend','succeed','imitate','noise','scramble','fit','safe')


def code():return sha(Path(__file__).read_bytes()+experiment().encode())


def ledger(path,end):
    con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads(con.execute('select stamp from settings where i=0').fetchone()[0])
    check(cfg['code']==experiment() and 40<=end<=1024 and end%8==0,'fitting scope')
    source=[]
    groups=[[],[]]
    counts=Counter()
    for i in range(0,end,8):
        b=read(con,i)
        check(b and b['i']==i,'missing group '+str(i))
        counts.update(b['counts'])
        source.append([i,b['key'],sha(raw([b['parents'],b['rows'],b['prices']]))])
        for row in b['rows']:
            parent=sha(raw(b['parents'][str(row['parent'])]))
            q={k:row[k] for k in ('full','depth','options','x','base')}
            slots=q['options']
            check(len(set(slots))==len(slots)>=2 and
                  slots[int(np.argmax(q['base']))]==row['frozen'][0],'bad sibling index')
            labels=[]
            for k,z in zip(slots,row['out'],strict=True):
                result=outcome(b['prices'],z)
                if result:
                    area,slack=result
                    check(area>=0 and slack>=0,'unpriced or late')
                    labels.append([1,int(k in row['ready']),slack,area,int(z['dead']>0),len(z['solution'][0])])
                else:labels.append([0,int(k in row['ready']),0,0,0,0])
            groups[int(i//8%5==4)].append(dict(q,label=labels,parent=parent))
    con.close()
    seen=set()
    parents=set()
    summary={}
    for slot,name in enumerate(['fit','selection']):
        keep=[]
        newparents=set()
        for row in groups[slot]:
            if row['parent'] in parents or row['full'] in seen:continue
            newparents.add(row['parent'])
            seen.add(row['full'])
            keep.append(row)
        parents.update(newparents)
        check(keep,'no data')
        summary[name]=dict(parents=len(newparents),rows=len(keep),removed=len(groups[slot])-len(keep),
            roots=sum(not q['depth'] for q in keep),options=sum(len(q['options']) for q in keep),
            mixed=sum(len({r[0] for r in q['label']})>1 for q in keep),
            distinct=sum(len({r[3] for r in q['label'] if r[0]})>1 for q in keep))
        groups[slot]=keep
    return groups,dict(source=sha(raw(cfg)),groups=source,split=summary),dict(counts)


def weight(y,m,arm,seed):
    good=(y[...,0]>0)&m
    cost=y[...,3]
    ready=(y[...,1]>0)&m
    # If a selected solution witnesses the action, a failed continuation
    # cannot disprove it. "safe" removes it from failure comparisons.
    if arm in ('safe','recover'):
        remove=ready&~good
        if arm=='safe':m=m&~remove
    ok=good.float()
    if arm in ('scramble','noise'):
        gen=torch.Generator().manual_seed(17*seed+19)
        mix=m if arm=='noise' else good
        order=torch.rand(cost.shape,generator=gen).masked_fill(~mix,2.).argsort(1)
        gather=order.gather(1,(mix.long().cumsum(1)-1).clamp_min(0))
        cost=torch.where(mix,cost.gather(1,gather),cost)
        ok=torch.where(mix,ok.gather(1,gather),ok)
        good=(ok>0)&m
    finish=pairs(-ok,m)
    price=pairs(cost,good)
    behavior=pairs(-ready.float(),m)
    if arm=='imitate':return behavior
    if arm=='spend':return price
    if arm=='succeed':return finish
    if arm=='safe':return finish*2.+price*.65+behavior*.35
    if arm=='recover':return finish*3.+price*.5+behavior
    if arm=='fit':return price+.35*finish
    return finish*2.+price


def loss_fn(net,x,base,mask,w,damp):
    shift=net(x)
    # Compare logit differences on the same legal set. Constrain the
    # magnitude of residuals even when all actions solve or all fail.
    s=base+shift
    pred=F.softplus(s[:,None,:]-s[:,:,None])
    return (pred*w).sum()/w.sum().clamp_min(1.)+damp*(shift.square()*mask).sum()/mask.sum().clamp_min(1)


@torch.inference_mode()
def score(head,data):
    x,y,b,m,root=data
    with accelerated():new=b+head(x)
    check(torch.isfinite(new).all(),'nonfinite')
    i=torch.arange(len(x))
    end=m&(y[...,0]==1)
    c=y[...,3]
    lo=c.masked_fill(~end,float('inf')).amin(1)
    old=b.masked_fill(~m,-1.e7).argmax(1)
    proposed=new.masked_fill(~m,-1.e7).argmax(1)
    first=end[i,old]
    last=end[i,proposed]
    a=c[i,old]
    z=c[i,proposed]
    report={}
    for name,subset in [('all',torch.ones_like(root)),('root',root),('late',~root),
                        ('mixed',end.any(1)&(m&~end).any(1))]:
        common=first&last&subset
        available=end.any(1)&subset
        diff=a-z
        report[name]=dict(n=int(subset.sum()),both=int(common.sum()),
            possible=int(available.sum()),switched=int(((old!=proposed)&subset).sum()),
            gained=int((last&~first&subset).sum()),lost=int((first&~last&subset).sum()),
            old=int((first&subset).sum()),new=int((last&subset).sum()),
            best_ref=int(((a<=lo+1.e-5)&first&available).sum()),
            best_new=int(((z<=lo+1.e-5)&last&available).sum()),
            cheaper=int(((diff>1.e-5)&common).sum()),dearer=int(((diff< -1.e-5)&common).sum()),
            area=float(z[common].double().sum()),prior=float(a[common].double().sum()),
            saved=float(diff[common].double().sum()),
            regret=float((z-lo)[last&subset].double().sum()))
    return report


def fit(a,arm,seed,job,data,dev,dst):
    torch.manual_seed(seed)
    z=cpu()
    x,y,b,m,root=data
    head=Head('shared',a.width,a.bound)
    head.normalize(x[m])
    weights=weight(y,m,arm,seed)
    check(weights.sum()>0,'training target absent')
    init=score(head,dev)
    check(init['all']['switched']==0,'bad initialization')
    files={'initial':export(dst.with_suffix('.base.safetensors'),head,job,seed,0,'fp32')}
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.025)
    rng=torch.Generator().manual_seed(199+seed)
    curve=[]
    for step in range(1,a.epochs+1):
        head.train()
        total=0.
        for ii in torch.randperm(len(x),generator=rng).split(a.batch):
            loss=loss_fn(head,x[ii],b[ii],m[ii],weights[ii],a.damp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(ii)
        curve.append(round(total/len(x),9))
    report={}
    for q in QUANT:
        path=dst.with_suffix('.'+q+'.safetensors')
        files[q]=export(path,head,job,seed,a.epochs,q)
        loaded,meta=restore(path,files[q])
        report[q]=score(loaded,dev)
    return dict(job=job,net=head.cfg,arm=arm,seed=seed,files=files,initial=init,history=curve,
           results=report,training_cpu=cpu()-z)


def verify(dst,record,job,seed,arm,dev):
    check(record['job']==job and record['seed']==seed and record['arm']==arm,'wrong fit')
    for name,suffix in [('initial','base'),('fp32','fp32'),('int8','int8')]:
        net,meta=restore(dst.with_suffix('.'+suffix+'.safetensors'),record['files'][name])
        check(meta['seed']==seed and meta['job']==job and meta['net']==record['net'] and
              meta['quant']==('fp32' if suffix=='base' else suffix),'bad metadata')
        expected=record['initial'] if suffix=='base' else record['results'][name]
        check(score(net,dev)==expected,'score mismatch')


def main(a):
    freeze()
    t=cpu()
    groups,info,counts=ledger(a.ledger,a.end)
    cfg=dict(engine=code(),recipe=info,config={k:v for k,v in vars(a).items() if not isinstance(v,Path)})
    job=sha(raw(cfg))
    a.out.mkdir(exist_ok=True,parents=True)
    desc=a.out/'job.json'
    if desc.exists():check(json.loads(desc.read_bytes())==cfg,'different training run')
    else:desc.write_bytes(raw(cfg)+b'\n')
    tr,dev=map(tensors,groups)
    done={}
    print('job',job,info['split'],counts,round(cpu()-t,4),flush=True)
    for arm in a.arms:
        for seed in a.seeds:
            name=arm+str(seed)
            dst=a.out/(name+'.json')
            record=json.loads(dst.read_bytes()) if dst.exists() else fit(a,arm,seed,job,tr,dev,dst)
            verify(dst,record,job,seed,arm,dev)
            tmp=dst.with_suffix('.tmp')
            tmp.write_bytes(raw(record)+b'\n')
            os.replace(tmp,dst)
            done[name]=dict(files=record['files'],digest=sha(dst.read_bytes()),cpu=record['training_cpu'],
                     metrics=record['results']['int8'])
            def brief(k):
                q=done[name]['metrics'][k]
                return tuple(round(q[j],4) for j in ('gained','lost','best_new','best_ref',
                                                       'cheaper','dearer','saved'))
            print('fit',name,round(record['training_cpu'],4),round(cpu()-t,3),
                    brief('all'),brief('root'),resource.getrusage(0).ru_maxrss,flush=True)
    (a.out/'summary.json').write_bytes(raw(dict(job=job,experiments=done,counts=counts,
           cpu=sum(z['cpu'] for z in done.values()),session=cpu()-t,
           peak_kib=resource.getrusage(0).ru_maxrss))+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ledger','out'):p.add_argument(k,type=Path)
    for k,v in dict(end=1024,width=48,batch=64,bound=2.,damp=.04,lr=.0025,epochs=18).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,default=[3491,5711,6029])
    main(p.parse_args())
