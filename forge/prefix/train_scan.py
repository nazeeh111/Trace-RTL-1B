"""Supervised implementation learning on sibling carry graphs.

Whole arithmetic families have already been assigned to the transfer
set. Checkpoint deterministically at group boundaries. Model selection
uses only width-held-out development implementations.
"""
from scan_model import (Network,describe,pack,signature,Policy,KIND,torch,nn,
                        F,np,sha,read,store,quantize_model,Path)
from tasks import families,recipe,circuit,load,write,digest,random,resource,shutil,LIB_HASH
import json,time,argparse,math,os

def dataset(args):
    groups=families()
    header=load(args.data/'groups.json')
    if (header['recipe']!=recipe() or header['library']!=LIB_HASH or
           header['partitions']!=json.loads(json.dumps(groups))):raise ValueError('dataset protocol')
    tasks=[(s,i,t) for s in ('dev','fit') for i,t in enumerate(groups[s])]
    random.Random(56135).shuffle(tasks)
    tasks=tasks[:args.preview or len(tasks)]
    lists=dict(fit=[],dev=[])
    seen=set();proof=[]
    cpu=wall=0.
    peak=0
    for part,i,task in tasks:
        raw=load(args.data/f'{part}-{i:04d}.json')
        rows=raw['cases']
        if list(task)!=raw['task'] or len(rows)!=header['count']:raise ValueError('wrong group')
        proof.append((part,i,digest(json.dumps(rows,sort_keys=True).encode())))
        features=[];target=[]
        for r in rows:
            plan=r['plan']
            g=circuit(task,plan)
            key=digest(g.binary())
            if key!=r['source'] or key in seen:raise ArithmeticError('duplicate or altered graph')
            seen.add(key)
            features.append(describe(g,plan))
            target.append([r['area'],2.-r['slack']])
        pair=torch.tensor(target,dtype=torch.float32)
        if not pair.isfinite().all() or not (pair>0).all():raise ValueError('measurements')
        lists[part].append((task,pack(features),pair))
        t,w=raw['cpu_wall']
        cpu+=t;wall+=w;peak=max(peak,raw['peak_kib'])
    if not all(lists.values()):raise ValueError('empty partition')
    return lists,dict(protocol=header['recipe'],library=LIB_HASH,groups={k:len(v) for k,v in lists.items()},
           manifest=digest(repr(proof).encode()),mappings=len(seen),preview=args.preview,
           measurement=dict(cpu=cpu,sum_wall=wall,peak_kib=peak))

def batch(rows):
    k=max(x[0].shape[1] for _,x,_ in rows)
    obs=[]
    for j in range(3):
        obs.append(torch.cat([F.pad(x[j],((0,0) if j==0 else ())+(0,k-x[j].shape[1]))
                              for _,x,_ in rows]))
    return obs,torch.stack([a for _,_,a in rows])

def loss(model,rows,seed):
    obs,labels=batch(rows)
    scores=model(*obs).reshape_as(labels)
    if model.mode=='shuffle':
        rng=torch.Generator().manual_seed(seed)
        labels=torch.stack([x[torch.randperm(len(x),generator=rng)] for x in labels])
    diff=(scores.log()-labels.log())
    centered=diff-diff.mean(dim=1,keepdim=True)
    # Pairwise preference and absolute calibration have different jobs.
    # Centering lets small differences within one problem affect learning.
    robust=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.10,reduction='none')
    contrast=F.smooth_l1_loss(centered,torch.zeros_like(diff),beta=.04,reduction='none')
    margin=labels.log()[:,:,None,:]-labels.log()[:,None,:,:]
    delta=scores.log()[:,:,None,:]-scores.log()[:,None,:,:]
    preference=F.softplus(-delta*margin.sign()*12.)*(margin.abs().clamp_max(.30))
    obj=(robust+1.7*contrast).mean((0,1))+.55*preference.mean((0,1,2))
    return obj[0]+(.0 if model.mode=='area' else .65)*obj[1]

@torch.inference_mode()
def test(model,rows,mask=False):
    model.eval()
    obs,y=batch(rows)
    guess=model(*obs,mask).view_as(y)
    def metric(y,z):
        t=y[:,:,None,:]-y[:,None,:,:]
        q=z[:,:,None,:]-z[:,None,:,:]
        eligible=t.abs()>y[:,None,:,:]*.02
        correct=(q*t>0)&eligible
        return ((z-y).abs()/y).mean((0,1)).tolist(),(correct.sum((0,1,2))/eligible.sum((0,1,2)).clamp_min(1)).tolist()
    errors,ranking=metric(y,guess)
    chosen=[];potential=[]
    # Predeclared auxiliary delay targets measure regret. Report these
    # separately from actual primary STA constraints in deployment.
    for target in (2.,1.6,1.2):
        def budget(v):return v[...,0]*(1.+2.5*(v[...,1]-target).relu())
        value=budget(y)
        best=value.amin(1)
        take=budget(guess).argmin(1)
        achieved=value.gather(1,take[:,None]).flatten()
        chosen.append(float((achieved/best-1).mean()))
        potential.append(float((value[:,0]/best-1).mean()))
    rating=errors[0]+.5*errors[1]+sum(chosen)/3.
    return dict(mape=errors,correct=ranking,regret=chosen,ripple=potential,rating=rating)

def train(args,data,meta,load_time,mode,seed,out):
    torch.manual_seed(seed)
    config=dict(width=args.width,layers=args.layers,mode=mode)
    model=Network(**config)
    model.calibrate(torch.cat([x[0].reshape(-1,x[0].size(-1)) for _,x,_ in data['fit']]))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.025,foreach=False)
    info=dict(kind=KIND,config=config,epochs=args.epochs,lr=args.lr,batch=args.batch,seed=seed,
        features=signature(),code=sha(Path(__file__)),data=meta['manifest'],params=sum(p.numel() for p in model.parameters()))
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'step.pt'
    best=None;track=[];epoch=updates=pos=0;prior=[0.,0.]
    if ck.exists():
        previous=torch.load(ck,map_location='cpu',weights_only=True)
        if previous['info']!=info:raise ValueError('different run')
        model.load_state_dict(previous['model']);opt.load_state_dict(previous['opt'])
        epoch,updates,pos=previous['cursor']
        best=previous['best'];track=previous['history'];prior=previous['elapsed']
        print('resumed',mode,seed,epoch,updates,pos,flush=True)
    else:store(out/'initial.safetensors',model.state_dict(),dict(info,epoch=0))
    t=time.process_time();w=time.monotonic()
    def elapsed():return [time.process_time()-t+prior[0],time.monotonic()-w+prior[1]]
    def save():
        tmp=ck.with_suffix('.new')
        torch.save(dict(info=info,model=model.state_dict(),opt=opt.state_dict(),cursor=(epoch,updates,pos),
                        history=track,elapsed=elapsed(),best=best),tmp)
        tmp.replace(ck)
    while epoch<args.epochs:
        model.train()
        indices=list(range(len(data['fit'])))
        random.Random(1747*seed+epoch).shuffle(indices)
        decay=math.cos((math.pi/2)*epoch/args.epochs)**2
        opt.param_groups[0]['lr']=args.lr*(.08+.92*decay)
        for j in range(pos,len(indices),args.batch):
            rows=[data['fit'][i] for i in indices[j:j+args.batch]]
            opt.zero_grad(set_to_none=True)
            loss(model,rows,seed*101+updates).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            pos=j+len(rows);updates+=1
            if updates==args.until or updates%args.every==0:
                save()
                if updates==args.until:return False
        pos=0;epoch+=1
        dev=test(model,data['dev'])
        if best is None or dev['rating']<best:
            store(out/'best.safetensors',model.state_dict(),dict(info,epoch=epoch))
            best=dev['rating']
        track.append(dict(epoch=epoch,updates=updates,dev=dev,elapsed=elapsed()))
        save()
        if epoch in (1,args.epochs) or epoch%5==0:
            print(mode,seed,epoch,updates,[round(v,4) for v in dev['mape']+dev['regret']],list(map(round,elapsed())),flush=True)
    store(out/'final.safetensors',model.state_dict(),dict(info,epoch=epoch))
    chosen,params=read(out/'best.safetensors')
    model.load_state_dict(params)
    dev=dict(full=test(model,data['dev']),mask=test(model,data['dev'],True),
             int8=test(quantize_model(model),data['dev']))
    write(out/'report.json',dict(meta=chosen,source=meta,load=load_time,history=track,development=dev,
           cpu_wall=elapsed(),gpu_seconds=0,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('test',mode,seed,chosen['epoch'],dev['full'],flush=True)
    return True

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(args.out).free<1<<29:raise OSError('capacity')
    if min(args.epochs,args.batch,args.lr,args.every)<=0:raise ValueError('budget')
    now=time.process_time();wall=time.monotonic()
    data,meta=dataset(args)
    used=[time.process_time()-now,time.monotonic()-wall]
    print('loaded',meta,used,flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            d=args.out/f'{mode}-{seed}'
            if (d/'report.json').exists():
                record=load(d/'report.json')
                if (record['source']['manifest']!=meta['manifest'] or record['meta']['code']!=sha(Path(__file__))
                    or record['meta']['features']!=signature()):raise ValueError('different checkpoint')
                continue
            if not train(args,data,meta,used,mode,seed,d):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    for k,v in dict(width=32,layers=2,epochs=28,batch=4,until=0,every=128,preview=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.0035)
    p.add_argument('--seeds',nargs='+',type=int,default=[127,623,905])
    p.add_argument('--modes',nargs='+',default=['joint','shape','local','aig','shuffle','area'])
    run(p.parse_args())
