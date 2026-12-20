"""Broaden the legal action frontier, then select on actual synthesis.

A likelihood for any correct gate may assign negligible mass to all
but one gate. Compare that objective against explicitly covering all
currently executable gates of the teacher, with identical examples,
initialization, optimizer, development cases and decoding budget.
"""
from train_operand import (data,prepare,evaluate,read,store,Totals,schedule,save_state,
                           fingerprint,Operands,KIND,memory,capacity)
from operand import Policy
from pathlib import Path
from trial import select,check
from rollout import digest,write
from package import sha
import time,math,json,argparse,torch

class Rescale:
    def __init__(self,net,temperature):
        if not .1<=temperature<=10.:raise ValueError('temperature')
        self.net=net
        self.temperature=temperature
    def predict(self,batch):
        return self.net.predict(batch)/self.temperature

def objective(logits,target,strength):
    if not target.any(1).all() or not 0.<=strength<=1.:raise ValueError('incorrect supervision')
    k=target.sum(1).float()
    lp=logits.log_softmax(1)
    mass=lp.masked_fill(~target,-1.e4).logsumexp(1)
    gap=mass-k.log()-(lp*target).sum(1)/k
    return (-mass+strength*gap).mean(),gap.detach().mean().item()

def decode(cases,policy,temperature=1.):
    net=('contract',1,Rescale(Policy(policy),temperature))
    return check(cases,str(policy),'dev',4,'joint',0,7,net)[0]

def sweep(args,cases):
    args.out.mkdir(parents=True,exist_ok=True)
    report=args.out/'temperatures.json'
    result=json.loads(report.read_text()) if report.exists() else {}
    for name,path in args.sweep:
        for temp in args.temperatures:
            key=f'{name}-{temp}'
            expected=dict(temperature=temp,weights=sha(path),manifest=digest([k for k,*_ in cases]))
            if key in result:
                if result[key]['inputs']!=expected:raise ValueError('changed sweep')
                continue
            row=decode(cases,path,temp)
            result[key]=dict(inputs=expected,summary=row)
            write(report,result)
            print('sweep',key,row.get('solved',0),row.get('cheaper',0),row['nominal'],row['cpu'],flush=True)

def train(args,j,source,examples,snapshot,loading,cases):
    d=args.out/(j+'-'+str(args.seed))
    d.mkdir(exist_ok=True,parents=True)
    start=time.process_time();wall=time.monotonic()
    initial,tensors=read(source)
    cfg=initial['config']
    if initial['code']!=fingerprint() or initial['kind']!=KIND or cfg['mode']!='scratch':
        raise ValueError('a scratch operand model is required')
    checkmem=capacity(cfg,d,'cpu',args.batch)
    if checkmem['estimate']>checkmem['available'] or checkmem['disk_estimate']>checkmem['disk_available']:
        raise MemoryError('resource bound')
    strength=0. if j=='marginal' else args.strength
    meta=dict(kind=KIND,code=fingerprint(),training=sha(Path(__file__)),config=cfg,
              source=sha(source),manifest=snapshot['manifest'],selection=digest([k for k,*_ in cases]),
              strength=strength,epochs=args.epochs,seed=args.seed,lr=args.lr,batch=args.batch,
              parameters=checkmem['parameters'],decoder=None)
    model=Operands(**cfg)
    model.load_state_dict(tensors)
    fit=examples['fit']
    opt=torch.optim.AdamW(model.parameters(),weight_decay=.015,lr=args.lr,betas=(.9,.97),foreach=False)
    nsteps=len(schedule(fit,args.batch))*args.epochs
    ck=d/'state.pt'
    epoch=cursor=updates=0;previous=[0.,0.];history=[];partial=0.
    best=None
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        if state['meta']!=meta:raise ValueError('stale checkpoint')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        epoch=state['epoch'];cursor=state['cursor'];updates=state['updates'];partial=state['partial']
        history=state['history'];previous=state['times'];best=state['best']
        del state
        print('recovered',j,updates,epoch,cursor,flush=True)
    def elapsed():return [previous[0]+time.process_time()-start,previous[1]+time.monotonic()-wall]
    def save():
        save_state(ck,dict(meta=meta,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                           cursor=cursor,updates=updates,partial=partial,times=elapsed(),history=history,best=best))
    while epoch<args.epochs:
        model.train()
        tasks=schedule(fit,args.batch,args.seed*1009+epoch)
        for n,i in tasks[cursor:]:
            x,y=fit[n]
            rate=args.lr*(.56+.44*math.cos(math.pi*updates/nsteps))*min(1.,(updates+1)/32.)
            opt.param_groups[0]['lr']=rate
            opt.zero_grad(set_to_none=True)
            loss,gap=objective(model(x[i],n),y[i],strength)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            partial+=gap*len(i);cursor+=1;updates+=1
            if updates%args.every==0 or updates==args.until:
                save()
                print(j,epoch,'steps',updates,'elapsed',list(map(round,elapsed())),flush=True)
                if updates==args.until:return
        path=d/'final.safetensors'
        store(path,model.state_dict(),dict(meta,epoch=epoch+1))
        dev=evaluate(model,examples['dev'],args.batch,'cpu')
        row=decode(cases,path)
        score=(row['retained'],-row.get('solved',0),dev['loss'])
        if best is None or score<best:
            store(d/'best.safetensors',model.state_dict(),dict(meta,epoch=epoch+1))
            best=score
        epoch+=1;cursor=0
        history.append(dict(epoch=epoch,updates=updates,dev=dev,search=row,
                   mean_frontier_kl=partial/snapshot['fit_states'],times=elapsed()))
        print(j,'epoch',epoch,'dev@1',dev['top1'],'search',row.get('solved',0),row['nominal'],flush=True)
        partial=0.
        save()
    head,tensors=read(d/'best.safetensors')
    model.load_state_dict(tensors)
    mixed=evaluate(model,examples['mixed'],args.batch,'cpu')
    tokens=sum(2*n*len(x) for n,(x,y) in fit.items())*args.epochs
    result=dict(meta=head,history=history,mixed=mixed,dataset=snapshot,load=loading,times=elapsed(),
                peak_kib=memory(),tokens=tokens,parameters=checkmem['parameters'])
    write(d/'report.json',result)
    print(j,'mixed',mixed,'best',head['epoch'],'cpu,wall',elapsed(),flush=True)

def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cases=select(args.source,args.start,args.stop,'dev',args.count)
    if args.sweep:
        sweep(args,cases)
        return
    if min(args.batch,args.epochs,args.every)<1:raise ValueError('budget')
    tic=time.process_time();wall=time.monotonic()
    rows,snapshot=data(args.bank,args.stop)
    examples=prepare(rows)
    del rows
    loading=[time.process_time()-tic,time.monotonic()-wall]
    print('prepare',snapshot,loading,memory(),flush=True)
    for mode in args.modes:
        train(args,mode,args.initial,examples,snapshot,loading,cases)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','bank','initial','out'):p.add_argument(name,type=Path)
    p.add_argument('--sweep',nargs=2,action='append')
    p.add_argument('--temperatures',nargs='+',type=float,default=[.5,1.,1.8,3.])
    p.add_argument('--modes',nargs='+',choices=['marginal','coverage'],default=['marginal','coverage'])
    for k,v in dict(start=0,stop=1190,count=256,epochs=5,seed=222,batch=128,every=160,until=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.00045)
    p.add_argument('--strength',type=float,default=.5)
    main(p.parse_args())
