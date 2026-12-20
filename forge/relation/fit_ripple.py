"""Learn the consequences of swapping one legal realization for another."""
from interventions import load,sha
from ripple import Value,join,torch,F,fingerprint,KIND,INFLUENCE
from rollout import write
from package import store
from adapt_deep import save_state
from pathlib import Path
from collections import Counter
import random,json,math,time,resource,argparse

def batches(data,graphs,batch,seed):
    gen=random.Random(seed)
    order=list(data)
    gen.shuffle(order)
    for i in range(0,len(order),batch):
        graphs_in=[];left=[];right=[];truth=[];shuffle=[]
        for _,rows in order[i:i+batch]:
            offset=len(truth)
            values=[]
            for k,y in rows:
                left.extend(range(offset,len(truth)))
                right.extend([len(truth)]*(len(truth)-offset))
                graphs_in.append(graphs[k])
                truth.append(y)
                values.append(y)
            gen.shuffle(values)
            shuffle+=values
        yield (join(graphs_in),torch.tensor(left),torch.tensor(right),
               torch.tensor(truth),torch.tensor(shuffle))

def objective(pred,label,i,j,mode):
    expected=label[i]-label[j]
    delta=pred[i]-pred[j]
    # The smallest library area increment here is 0.266. Preserve ties
    # explicitly. A spurious advantage can be costly on a large tie set.
    tied=expected.abs()<.05
    scale=.66
    relative=F.smooth_l1_loss(delta/scale,expected/scale,reduction='none')
    relative=relative+.24*F.softplus(-expected.sign()*delta/.35)*(~tied)
    ranking=(relative*torch.where(tied,.35,1.)).mean()
    fit=F.smooth_l1_loss(pred/label.sqrt(),label.sqrt())
    return fit if mode=='regression' else ranking+.65*fit

def train(args,data,graphs,mode,seed,meta):
    d=args.out/(mode+'-'+str(seed))
    d.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    cfg=dict(width=args.width,steps=args.depth,mode=mode)
    net=Value(**cfg)
    info=dict(meta,config=cfg,parameters=sum(p.numel() for p in net.parameters()),seed=seed)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.02,foreach=False)
    ck=d/'state.pt'
    previous=[0.,0.];history=[]
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        if state['info']!=info:raise ValueError('stale state')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history=state['history'];previous=state['elapsed']
        print('recovered',mode,seed,len(history),flush=True)
    else:store(d/'initial.safetensors',net.state_dict(),dict(info,epoch=0))
    begin=time.process_time();tick=time.monotonic()
    def elapsed():return [time.process_time()-begin+previous[0],time.monotonic()-tick+previous[1]]
    for ep in range(len(history),args.epochs):
        opt.param_groups[0]['lr']=args.lr*(.6+.4*math.cos(math.pi*ep/args.epochs))
        losses=[];totals=Counter()
        for inp,i,j,true,shuffled in batches(data,graphs,args.batch,seed*2927+ep):
            opt.zero_grad(set_to_none=True)
            area,weights=net(*inp)
            if mode=='nominal':
                group=inp[5]
                basis=inp[0][:,-INFLUENCE-2]
                target=torch.zeros_like(area).index_add_(0,group,basis)
            elif mode=='shuffle':target=shuffled
            else:target=true
            loss=objective(area,target,i,j,mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                sign=(area[i]-area[j])*(true[i]-true[j])
                decisive=(true[i]-true[j]).abs()>.05
                totals.update(pairs=len(i),changed=int(decisive.sum()),correct=int(((sign>0)&decisive).sum()),
                              graphs=len(true),mae=float((area-true).abs().sum()))
                losses.append(float(loss.detach()))
        history.append(dict(epoch=ep+1,loss=sum(losses)/len(losses),times=elapsed(),
                    examples=totals['graphs'],pairs=totals['pairs'],unequal=totals['changed'],
                    fit_accuracy=totals['correct']/max(1,totals['changed']),
                    fit_mae=totals['mae']/totals['graphs']))
        store(d/'final.safetensors',net.state_dict(),dict(info,epoch=ep+1))
        save_state(ck,dict(info=info,model=net.state_dict(),optimizer=opt.state_dict(),
                           elapsed=elapsed(),history=history))
        print(mode,seed,ep+1,round(history[-1]['fit_accuracy'],5),list(map(round,elapsed())),flush=True)
        if ep+1==args.until:return
    write(d/'report.json',dict(meta=info,history=history,elapsed=elapsed(),
                              peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def run(args):
    torch.set_num_threads(1)
    t=time.process_time();w=time.monotonic()
    data,graphs,summary,key=load(args.input,args.rollout)
    if args.count:data=data[:args.count]
    if not data or min(args.batch,args.epochs)<1:raise ValueError('empty run')
    meta=dict(kind=KIND,features=fingerprint(),training=sha(Path(__file__).read_bytes()),manifest=key,
              summary=summary,epochs=args.epochs,batch=args.batch,lr=args.lr,count=len(data))
    print('loaded',summary,'CPU,wall,RSS',round(time.process_time()-t,2),
          round(time.monotonic()-w,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    for seed in args.seeds:
        for mode in args.modes:train(args,data,graphs,mode,seed,meta)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('input','rollout','out'):p.add_argument(key,type=Path)
    p.add_argument('--modes',nargs='+',choices=['effect','structure','regression','nominal','shuffle'],
                  default=['effect','structure','regression'])
    p.add_argument('--seeds',nargs='+',type=int,default=[103,421,963])
    for key,x in dict(width=24,depth=2,batch=96,epochs=12,until=0,count=0).items():
        p.add_argument('--'+key,type=int,default=x)
    p.add_argument('--lr',type=float,default=.0025)
    run(p.parse_args())
