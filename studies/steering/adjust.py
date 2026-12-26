"""Calibrate a bus generator using the measured pairings in a prefix tree.

The generator still emits one decision at a time. There is no call to
synthesis or to a solve-time corpus in the deployed policy.
"""
from chooser import (Choice,restore,save,torch,F,file_sha,fingerprint,Path,sha,check)
from feedback import load,code as study
from tablegen import read,write
from apprentice import store_state
import random
import time
import resource
import argparse


MODES=['area','price','shuffle']


def code():
    return sha(Path(__file__).read_bytes()+(fingerprint()+study()).encode())


def tensors(net,bank):
    rows={}
    with torch.no_grad():
        for k,(x,y,m) in bank.items():
            x,y,m=map(torch.from_numpy,(x,y,m))
            p=torch.cat([net(group,k,True)[0] for group in x.split(64)])
            check(torch.isfinite(p).all(),'teacher')
            rows[k]=(x,y,m,p)
    return rows


def batches(table,seed,count):
    rng=random.Random(seed)
    seq=[]
    for n,group in table.items():
        ids=list(range(len(group[0])))
        if seed is not None:rng.shuffle(ids)
        seq.extend((n,torch.LongTensor(ids[i:i+count])) for i in range(0,len(ids),count))
    if seed is not None:rng.shuffle(seq)
    for n,idx in seq:
        yield n,(a.index_select(0,idx) for a in table[n])


def objective(z,y,p,root,which,regularization):
    y=y[:,:,which]
    visible=y.isfinite()
    teacher=F.softmax(-12*y,1)
    partial=F.log_softmax(z.masked_fill(~visible,-1e6),1)
    pred=F.kl_div(partial,teacher,reduction='none').sum(1)
    # Restrict drift on unlabeled choices with an identical regularizer
    # in each treatment, using the unchanged generator as teacher.
    keep=F.kl_div(F.log_softmax(z,1),F.softmax(p,1),reduction='none').sum(1)
    prob=1+root
    return ((pred+regularization*keep)*prob).sum()/prob.sum()


@torch.no_grad()
def assess(net,bank):
    net.eval()
    count=best=0
    regret=0.
    loss=0.
    total=0
    top=0
    measured=0
    for n,b in batches(bank,None,64):
        x,y,m,p=b
        z,value=net(x,n,True)
        check(torch.isfinite(z).all() and torch.isfinite(value).all(),'nonfinite score')
        loss+=len(x)*float(objective(z,y,p,m,0,0.))
        total+=len(x)
        # Evaluation concerns choices with labels. These numbers cannot
        # be substituted for the quality of executing the whole policy.
        rows=y[m.bool(),:,0]
        z=z[m.bool()]
        if len(z)==0:continue
        checked=rows.isfinite()
        i=z.masked_fill(~checked,-1e6).argmax(1,keepdim=True)
        lo=rows.amin(1)
        picked=rows.gather(1,i)[:,0]
        measured+=int(checked.gather(1,z.argmax(1,keepdim=True)).sum())
        count+=len(z)
        best+=int((picked==lo).sum())
        regret+=float((picked-lo).sum())
        top+=int((z.argmax(1)==p[m.bool()].argmax(1)).sum())
    check(count>0,'no pairings')
    return dict(count=count,best=best,regret=regret/count,loss=loss/total,unchanged=top,observed=measured)


def rank(x):return x['loss'],x['regret'],-x['best']


def run(a):
    t=time.process_time()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    net,header=restore(a.base)
    check(header['precision']=='float32','floating teacher required')
    book=read(a.book)
    train,meta=load(book,a.data,'train',a.count,a.extra,a.search)
    test,dev=load(book,a.data,'selection',a.val,a.dev_extra,a.search)
    train=tensors(net,train)
    test=tensors(net,test)
    which=MODES.index(a.mode)
    cfg=dict(code=code(),model=file_sha(a.base),fit=meta,selection=dev,mode=a.mode,
        epochs=a.epochs,rate=a.rate,penalty=a.penalty,seed=a.seed,batch=a.batch)
    check(a.epochs>0 and a.batch>0 and a.penalty>0 and a.rate>0,'parameters')
    a.out.mkdir(parents=True,exist_ok=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=0.)
    checkpoint=a.out/'restart.pt'
    names={k:a.out/(k+'.safetensors') for k in ['initial','best','final','int8']}
    if checkpoint.exists():
        state=torch.load(checkpoint,weights_only=True,map_location='cpu')
        check(state['cfg']==cfg,'resume settings')
        net.load_state_dict(state['net'])
        optimizer.load_state_dict(state['optimizer'])
        best,record=state['best'],state['report']
        check(file_sha(names['initial'])==record['initial'],'wrong origin')
        copy=Choice(**net.cfg)
        copy.load_state_dict(best)
        check(save(copy,names['best'],dict(plan=cfg,epoch=record['index']))==record['best'],'best checkpoint')
    else:
        saved=save(net,names['initial'],dict(plan=cfg,epoch=0))
        init=assess(net,test)
        best={k:v.clone() for k,v in net.state_dict().items()}
        record=dict(config=cfg,cpu=0.,wall=0.,peak_kib=0,gpu_seconds=0,initial=saved,steps=0,
                    metrics=[init],index=0,best=save(net,names['best'],dict(plan=cfg,epoch=0)))
    print('initial',record['metrics'][0],meta['stats'],flush=True)
    previous=record['cpu']
    offset=record['wall']
    for epoch in range(len(record['metrics']),min(a.until or a.epochs,a.epochs)+1):
        net.train()
        value=0.
        total=0
        for n,group in batches(train,a.seed+epoch,a.batch):
            x,y,m,p=group
            optimizer.zero_grad(set_to_none=True)
            z,_=net(x,n,True)
            v=objective(z,y,p,m,which,a.penalty)
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            record['steps']+=1
            total+=len(x)
            value+=float(v.detach())*len(x)
        stats=assess(net,test)
        stats['training']=value/total
        if rank(stats)<rank(record['metrics'][record['index']]):
            record.update(index=epoch,best=save(net,names['best'],dict(plan=cfg,epoch=epoch)))
            best={k:v.clone() for k,v in net.state_dict().items()}
        record['metrics'].append(stats)
        record.update(cpu=time.process_time()-t+previous,wall=time.monotonic()-wall+offset,
                      peak_kib=max(record['peak_kib'],resource.getrusage(0).ru_maxrss))
        store_state(checkpoint,dict(cfg=cfg,report=record,net=net.state_dict(),optimizer=optimizer.state_dict(),best=best))
        print(epoch,stats['best'],stats['observed'],round(stats['regret'],5),round(stats['loss'],4),
              round(record['cpu'],4),flush=True)
    if len(record['metrics'])<=a.epochs:return
    record['final']=save(net,names['final'],dict(plan=cfg,epoch=a.epochs))
    net,info=restore(names['best'])
    record['int8']=save(net,names['int8'],info['training'],True)
    record['quantized']=assess(restore(names['int8'])[0],test)
    write(a.out/'report.json',record)
    print('best',record['index'],record['best'],record['quantized'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['book','data','base','out']:p.add_argument(k,type=Path)
    for k in ['extra','dev-extra','search']:p.add_argument('--'+k,type=Path)
    p.add_argument('--mode',choices=MODES,required=True)
    for k,v in dict(count=384,val=48,seed=1031,penalty=.35,epochs=12,rate=.00025,batch=32,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
