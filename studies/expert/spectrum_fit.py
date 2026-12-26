"""Train a signed operand policy on joint support and priced continuation labels."""
from augment import paired,require,code as paired_code,STRIPE
from continual import objective,choices,measure,write,LABELS
from spectrum import (Decoder,CHANNELS,conditional,bundle,restore,code,sha,check,
                      torch,F,np,Path)
from package import sha as file_sha
from collections import defaultdict,Counter
import sqlite3
import json
import shutil
import argparse
import random
import time
import resource
import math


def version():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('continual.py').read_bytes()
               +paired_code().encode()+code().encode())


def stripe(db,aux,fold,s,limit):
    group=defaultdict(list)
    for r,n,x,y,c,src,d,t,f in paired(db,aux,fold,s,limit=limit if fold=='fit' else 0):
        group[n].append((np.concatenate((x,f),axis=1),y.copy(),c.copy(),src,d,t))
    return group


def blocks(group,cap,rng=None):
    ranges=[]
    for n,rows in sorted(group.items()):
        if rng:rng.shuffle(rows)
        size=min(96,max(4,cap//(5*n*(n-1)//2)))
        for i in range(0,len(rows),size):ranges.append((n,i,size))
    if rng:rng.shuffle(ranges)
    for n,i,size in ranges:
        x,y,c,s,d,t=zip(*group[n][i:i+size])
        yield n,torch.from_numpy(np.stack(x)),torch.from_numpy(np.stack(y)),torch.from_numpy(
            np.stack(c)),torch.tensor(s),torch.tensor(d),torch.tensor(t)


def calibrate(net,db,aux,limit,order):
    count=0
    mu=torch.zeros(CHANNELS,dtype=torch.float64)
    square=torch.zeros_like(mu)
    for i in order:
        for _,x,*_ in blocks(stripe(db,aux,'fit',i,limit),8192):
            v=x.reshape(-1,CHANNELS).double()
            mu+=v.sum(0)
            square+=v.square().sum(0)
            count+=len(v)
        if count>384000:break
    check(count>0,'calibration coverage')
    mu/=count
    net.mu.copy_(mu)
    net.sigma.copy_((square/count-mu.square()).clamp_min(.0064).sqrt())
    return count


def step(net,a,n,x,y,c,s,d,t,dev):
    logits,hazard=net(x,n)
    z,length=conditional(logits,hazard,n)
    if dev:
        stats=measure(z,y,c,s,d,t)
        observed=(d>=2)|(n<=6)
        truth=torch.where(d==2,0,torch.where(d==3,1,2))
        stats.update(distance=int((observed&(length.argmax(1)==truth)).sum()),known=int(observed.sum()))
        return None,stats
    # On a censored state we only know d > horizon. Beyond arity six
    # the log probability in column 2 is exactly log P(d > 2).
    bucket=torch.where(d==2,0,torch.where(d==3,1,2))
    target=choices(y,d,a.label)
    use=target.any(1)
    # A witness need not be optimal. With witness-only supervision, there
    # is no label on a deviating branch so it supplies no move loss.
    duration=-length.gather(1,bucket[:,None])[:,0]
    total=a.survival*duration.sum()
    with torch.no_grad():
        stats=Counter(states=len(x),literals=2*n*len(x),actions=y.numel(),labeled=int(use.sum()),
                      exact=int((d>=2).sum()),hazard=float(duration.sum()))
    if use.any():
        by_step=logits.gather(1,bucket[:,None,None].expand(-1,1,logits.size(2)))[:,0]
        branch=objective(by_step[use],target[use],a.coverage)
        marginal=objective(z[use],target[use],a.coverage)
        weight=torch.where(d[use]>=2,a.exact,1.)
        total=total+((a.branch*branch+(1.-a.branch)*marginal)*weight).sum()
        with torch.no_grad():
            stats.update(policy=float(marginal.sum()),hits=int(target[use].gather(1,z[use].argmax(1,keepdim=True)).sum()))
    return total,stats


@torch.inference_mode()
def validation(net,a,db,aux,stripes):
    net.eval()
    total=Counter()
    for i in stripes:
        group=stripe(db,aux,'dev',i,a.limit)
        for batch in blocks(group,a.cap):
            total.update(step(net,a,*batch,True)[1])
    return dict(total)


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    t=time.process_time();w=time.monotonic()
    check(1<=a.epochs<=100 and a.cap>=512 and 0<=a.branch<=1 and
          0<=a.coverage<=1 and a.exact>0 and a.survival>=0 and a.every>0,'invalid schedule')
    db,aux=[sqlite3.connect(f'file:{p}?mode=ro',uri=True,timeout=60) for p in (a.targets,a.support)]
    cfg,splits=require(db,aux,a.limit)
    all_stripes=list(range(cfg['experts']//STRIPE))
    stripes=all_stripes[:a.stripes or None]
    check(0<len(stripes)<=len(all_stripes),'routing')
    arch=dict(width=a.width,layers=a.layers,mode=a.mode)
    args={k:v for k,v in vars(a).items() if k not in ('targets','support','out','every','until')}
    meta=dict(version=version(),schedule=args,architecture=arch,splits=splits,
              partial=bool(a.limit or stripes!=all_stripes))
    net=Decoder(**arch)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    a.out.mkdir(parents=True,exist_ok=True)
    check(shutil.disk_usage(a.out).free>1<<29,'disk')
    progress=a.out/'state.pt'
    previous=0.,0.
    if progress.exists():
        state=torch.load(progress,map_location='cpu',weights_only=True)
        check(meta==state['config'],'training configuration changed')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        book=state['book']
        previous=book['cpu'],book['wall']
        print('recovered',book['epoch'],book['block'],book['updates'])
    else:
        order=stripes.copy()
        random.Random(624).shuffle(order)
        count=calibrate(net,db,aux,a.limit,order)
        book=dict(epoch=0,block=0,updates=0,calibration=count,history=[],current={},best=None,
                  parameters=sum(v.numel() for v in net.parameters()),gpu_seconds=0)
        bundle(a.out/'initial.safetensors',net,meta)
    def stamp():
        book.update(cpu=previous[0]+time.process_time()-t,wall=previous[1]+time.monotonic()-w,
                    peak_kib=max(book.get('peak_kib',0),resource.getrusage(0).ru_maxrss))
    def save():
        tmp=progress.with_suffix('.part')
        stamp()
        torch.save(dict(config=meta,net=net.state_dict(),opt=opt.state_dict(),book=book),tmp)
        tmp.replace(progress)
    print('model',book['parameters'],splits)
    fresh=0
    for epoch in range(book['epoch'],a.epochs):
        net.train()
        order=stripes.copy()
        random.Random(a.seed+epoch).shuffle(order)
        stats=Counter(book['current'])
        for j in range(book['block'],len(order)):
            s=order[j]
            group=stripe(db,aux,'fit',s,a.limit)
            rng=random.Random(1793*epoch+a.seed+143*s)
            for batch in blocks(group,a.cap,rng):
                opt.zero_grad(set_to_none=True)
                scale=(epoch+j/len(order))/a.epochs
                rate=a.lr*(.16+.84*math.cos(math.pi*.5*scale)**2)*min(1.,(book['updates']+1)/32)
                for p in opt.param_groups:p['lr']=rate
                loss,record=step(net,a,*batch,False)
                (loss/max(12,record['states'])).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                book['updates']+=1
                stats.update(record)
            del group
            book.update(block=j+1,current=dict(stats))
            fresh+=1
            if fresh%a.every==0 or fresh==a.until:
                save()
                print('step',epoch,j+1,stats['states'],round(stats['policy']/max(1,stats['labeled']),5),round(book['cpu'],2))
                if fresh==a.until:return
        dev=validation(net,a,db,aux,stripes)
        if stripes==all_stripes:
            check(stats['states']==splits['fit']['states'] and dev['states']==splits['dev']['states'],'epoch coverage')
        score=(dev.get('cells_hit',0),dev.get('short_hit',0),dev.get('witness_hit',0),-dev.get('cells_nll',0.))
        if book['best'] is None or tuple(book['best'][0])<score:
            book['best']=(score,epoch+1)
            bundle(a.out/'best.safetensors',net,dict(meta,epoch=epoch+1))
        book['history'].append(dict(epoch=epoch+1,train=dict(stats),dev=dev))
        book.update(epoch=epoch+1,block=0,current={})
        save()
        print('epoch',epoch+1,dev.get('cells_hit'),dev.get('cells'),dev.get('root_hit'),dev.get('witness_hit'),
              dev.get('short_four'),round(book['cpu'],2),book['peak_kib'])
    bundle(a.out/'final.safetensors',net,dict(meta,epoch=a.epochs))
    best,source=restore(a.out/'best.safetensors')
    check(book['history'][book['best'][1]-1]['dev']==validation(best,a,db,aux,stripes),'export mismatch')
    bundle(a.out/'int8.safetensors',best,dict(meta,epoch=book['best'][1]),int8=True)
    q,_=restore(a.out/'int8.safetensors')
    book['quantized']=validation(q,a,db,aux,stripes)
    book['weights']={p.stem:file_sha(p) for p in sorted(a.out.glob('*.safetensors'))}
    stamp()
    write(a.out/'report.json',dict(config=meta,**book))
    print('complete',book['best'],book['quantized'].get('cells_hit'),round(book['cpu'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('targets','support','out'):p.add_argument(k,type=Path)
    p.add_argument('--label',choices=tuple(LABELS),default='cells')
    p.add_argument('--mode',choices=('plain','polarity','unsigned','full','local'),default='full')
    for k,v in dict(seed=849,width=32,layers=1,epochs=6,cap=8192,every=6,until=0,
                    limit=0,stripes=0,lr=.0025,branch=.45,survival=.3,coverage=.23,exact=1.2).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
