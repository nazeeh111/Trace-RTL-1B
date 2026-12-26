"""Train a shared support adapter and the attention path of a sparse model.

Do not update the shared reference FFNs here. This preserves an exact
common origin for the residual matrices of all existing experts.
"""
from fusion import (initialize,restore,save,signature,WIDTH,check,sha,file_sha,
                    quantize_model,Path,torch)
from spectrum_fit import stripe,blocks
from augment import require,STRIPE,code as sources
from continual import choices,objective,measure,write,LABELS,BASE
from switch_model import parameters
from collections import Counter
import time
import argparse
import math
import random
import resource
import sqlite3
import shutil


def code():
    names=['continual.py','spectrum_fit.py','condition.py']
    return sha(b''.join(Path(__file__).with_name(k).read_bytes() for k in names)+(signature()+sources()).encode())


def calibrate(net,db,aux,limit,ids):
    count=0
    mu=torch.zeros(WIDTH,dtype=torch.float64)
    var=torch.zeros(WIDTH,dtype=torch.float64)
    for s in ids:
        for _,x,*args in blocks(stripe(db,aux,'fit',s,limit),8192):
            f=x[:,:,-WIDTH:].reshape(-1,WIDTH).double()
            count+=len(f)
            mu+=f.sum(0)
            var+=f.square().sum(0)
        if count>384000:break
    check(count>0,'no training calibration')
    mu/=count
    net.center.copy_(mu)
    net.scale.copy_((var/count-mu.square()).clamp_min(.0064).sqrt())
    return count


@torch.inference_mode()
def validation(net,a,db,aux,stripes):
    net.eval()
    rows=Counter()
    for s in stripes:
        examples=stripe(db,aux,'dev',s,a.limit)
        for n,x,*targets in blocks(examples,a.cap):
            rows.update(measure(net(x,n),*targets))
    return dict(rows)


def update(net,opt,a,batch):
    n,x,y,c,s,d,t=batch
    target=choices(y,d,a.label)
    use=target.any(1)
    counts=Counter(states=len(x),inputs=2*n*len(x),actions=y.numel(),labeled=int(use.sum()))
    if not use.any():return counts
    opt.zero_grad(set_to_none=True)
    z=net(x[use],n)
    primary=objective(z,target[use],a.coverage)
    if a.label=='cells' and a.soft:
        short=choices(y,d,'short')[use]
        primary=(1-a.soft)*primary+a.soft*objective(z,short,a.coverage)
    weights=torch.where(d[use]>=2,a.exact,1.)*torch.where(t[use]==0,a.root,1.)
    (torch.sum(primary*weights)/max(len(z),16)).backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        counts.update(loss=float(primary.sum()),grad=float(norm),updates=1,
                      hits=int(target[use].gather(1,z.argmax(1,keepdim=True)).sum()))
    return counts


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    check(1<=a.epochs<=40 and 0<=a.coverage<=1 and 0<=a.soft<=1 and
          0<a.lr<=.01 and 0<=a.base_lr<=.003 and a.every>0 and a.cap>=512,'schedule')
    clock=time.process_time()
    wall=time.monotonic()
    db,aux=[sqlite3.connect(f'file:{file}?mode=ro',uri=True,timeout=60) for file in (a.targets,a.support)]
    conf,splits=require(db,aux,a.limit)
    stripes=list(range(conf['experts']//STRIPE))
    if a.stripes:
        check(1<=a.stripes<len(stripes),'partial study')
        stripes=stripes[:a.stripes]
    cfg={k:v for k,v in vars(a).items() if k not in ('targets','support','base','out','until','every')}
    plan=dict(code=code(),splits=splits,schedule=cfg,base=file_sha(a.base))
    net,config=initialize(a.base,a.mode)
    frozen=set(parameters(net))
    shared=[]
    project=list(net.project.parameters())
    for k,v in net.named_parameters():
        if k in frozen or (a.base_lr==0 and not k.startswith('project.')):v.requires_grad_(False)
        elif not k.startswith('project.'):shared.append(v)
    opt=torch.optim.AdamW([dict(params=project,lr=a.lr),dict(params=shared,lr=a.base_lr)],
                          weight_decay=.01,foreach=False)
    a.out.mkdir(exist_ok=True,parents=True)
    check(shutil.disk_usage(a.out).free>384*1024**2,'disk')
    progress=a.out/'state.pt'
    previous=0.,0.
    if progress.exists():
        state=torch.load(progress,map_location='cpu',weights_only=True)
        check(state['plan']==plan,'changed training plan')
        history=state['history']
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        del state
        previous=history['cpu'],history['wall']
        print('resuming',history['epoch'],history['block'],history['updates'])
    else:
        ids=stripes.copy()
        random.Random(624).shuffle(ids)
        count=calibrate(net,db,aux,a.limit,ids)
        history=dict(epoch=0,block=0,updates=0,current={},epochs=[],gpu_seconds=0,calibration=count,
                     parameters=sum(v.numel() for v in net.parameters()),
                     trainable=sum(v.numel() for v in net.parameters() if v.requires_grad),best=None)
        save(net,config,a.out/'initial.safetensors',epoch=0,plan=plan)
    print('parameters',history['parameters'],history['trainable'],splits)
    def stamp():
        history.update(cpu=previous[0]+time.process_time()-clock,wall=previous[1]+time.monotonic()-wall,
                       peak_kib=max(history.get('peak_kib',0),resource.getrusage(0).ru_maxrss))
    def checkpoint():
        stamp()
        tmp=progress.with_suffix('.part')
        torch.save(dict(plan=plan,net=net.state_dict(),opt=opt.state_dict(),history=history),tmp)
        tmp.replace(progress)
    fresh=0
    for epoch in range(history['epoch'],a.epochs):
        net.train()
        order=stripes.copy()
        random.Random(a.seed+epoch).shuffle(order)
        total=Counter(history['current'])
        for i in range(history['block'],len(order)):
            s=order[i]
            rows=stripe(db,aux,'fit',s,a.limit)
            rng=random.Random(1793*epoch+a.seed+143*s)
            for batch in blocks(rows,a.cap,rng):
                point=(epoch+i/len(order))/a.epochs
                rate=(.16+.84*math.cos(.5*math.pi*point)**2)*min(1.,(history['updates']+1)/48)
                opt.param_groups[0]['lr']=a.lr*rate
                opt.param_groups[1]['lr']=a.base_lr*rate
                stats=update(net,opt,a,batch)
                total.update(stats)
                history['updates']+=stats['updates']
            del rows
            history.update(block=i+1,current=dict(total))
            fresh+=1
            if fresh%a.every==0 or fresh==a.until:
                checkpoint()
                print('step',epoch,i+1,total['labeled'],round(total['loss']/max(total['labeled'],1),5),
                      round(history['cpu'],3),round(history['wall'],3),history['peak_kib'])
                if fresh==a.until:return
        dev=validation(net,a,db,aux,stripes)
        if not a.stripes:
            for stats,fold in ((dev,'dev'),(total,'fit')):
                check(stats['states']==splits[fold]['states'],'missing states')
        cost=(dev.get('cells_hit',0),dev.get('short_hit',0),dev.get('witness_hit',0),-dev.get('cells_nll',0.))
        if history['best'] is None or tuple(history['best'][0])<cost:
            history['best']=(cost,epoch+1)
            save(net,config,a.out/'best.safetensors',epoch=epoch+1,plan=plan)
        history['epochs'].append(dict(epoch=epoch+1,train=dict(total),dev=dev))
        history.update(epoch=epoch+1,current={},block=0)
        checkpoint()
        print('epoch',epoch+1,cost,dev.get('root_hit'),round(history['cpu'],2))
    save(net,config,a.out/'final.safetensors',epoch=a.epochs,plan=plan)
    ref,_=initialize(a.base,a.mode)
    check(all(torch.equal(v,parameters(net)[k]) for k,v in parameters(ref).items()),'FFNs drifted')
    best,meta=restore(a.out/'best.safetensors')
    check(meta['training']['plan']==plan and validation(best,a,db,aux,stripes)==
          history['epochs'][history['best'][1]-1]['dev'],'failed export replay')
    history['int8']=validation(quantize_model(best),a,db,aux,stripes)
    history['weights']={p.stem:file_sha(p) for p in sorted(a.out.glob('*.safetensors'))}
    stamp()
    write(a.out/'report.json',dict(plan=plan,**history))
    print('completed',history['best'],history['int8'].get('cells_hit'),round(history['cpu'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('targets','support','out'):p.add_argument(k,type=Path)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--label',choices=tuple(LABELS),default='cells')
    p.add_argument('--mode',choices=('full','blind','unsigned','sign'),default='full')
    for k,v in dict(seed=534,epochs=3,cap=8192,every=3,until=0,limit=11520,stripes=0,lr=.003,
                    base_lr=.00012,coverage=.2,exact=1.2,root=1.25,soft=.12).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    run(p.parse_args())
