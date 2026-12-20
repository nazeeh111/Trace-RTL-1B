"""Fit operand-level adapters on circuit tokens from a frozen model.

All controls share examples and tensor shapes. The raw-embedding control
bypasses every transformer block. The off control has no token input.
"""
from set_policy import (Adapter,code,KIND,SHA,features,links,Scratch,address,torch,F,
                        nn,np,sha)
from set_cache import open_db,read
from trial import select
from bank import labels
from package import store,read as weights
from adapt_deep import save_state
from continuation import objective
from collections import Counter,defaultdict
from pathlib import Path
from rollout import digest,write
import random,time,resource,math,json,argparse

def dataset(args,fold,amount,cache,policy):
    data=select(args.source,args.start,args.stop,fold,amount)
    states=defaultdict(list);hidden=[]
    stamp=[];rows=Counter()
    for key,seed,typ,p,teacher in data:
        if typ in ('blend','mix') or fold=='mixed':raise ValueError('transfer tasks excluded')
        parts=list(labels(p,teacher,key))
        if not parts:continue
        h=read(cache,p).half()
        for x,q,target in parts:states[len(x)].append((len(hidden),x,q,target))
        rows.update(cases=1,tokens=len(p.inputs),states=len(parts))
        stamp.append((key,seed,sha_bytes(h),teacher.gates))
        hidden.append(h)
    prepared={}
    for n,group in sorted(states.items()):
        owner,x,link,z,y=[],[],[],[],[]
        lookup={v:i for i,v in enumerate(address(n))}
        for a in range(0,len(group),96):
            part=group[a:a+96]
            batch=[(t,p) for j,t,p,lab in part]
            f,b=features(batch,policy)
            target=torch.zeros_like(b,dtype=torch.bool)
            for i,(j,_,_,lab) in enumerate(part):target[i,[lookup[v] for v in lab]]=True
            owner.extend(j for j,*_ in part);x.append(f.half());z.append(b);y.append(target)
            link.append(links(batch,8))
        prepared[n]=(torch.tensor(owner),torch.cat(x),torch.cat(z),torch.cat(y),torch.cat(link))
    ctx=torch.zeros((len(hidden),8,2,2048),dtype=torch.float16)
    for i,h in enumerate(hidden):ctx[i,:len(h)]=h
    rows.update(requests=len(data))
    return prepared,ctx,dict(rows,manifest=digest(stamp))

def sha_bytes(h):
    import hashlib
    return hashlib.sha256(h.numpy().tobytes()).hexdigest()

def batches(table,batch,epoch=None):
    plan=[]
    g=torch.Generator()
    if epoch is not None:g.manual_seed(epoch)
    for n,part in table.items():
        total=len(part[0])
        ids=torch.arange(total) if epoch is None else torch.randperm(total,generator=g)
        plan.extend((n,idx) for idx in ids.split(batch))
    if epoch is not None:random.Random(epoch).shuffle(plan)
    return plan

def step(model,part,ctx,n,idx,mode,mask=False):
    parents,x,base,y,link=[v[idx] for v in part]
    h=ctx[parents,:,int(mode=='set')]
    logits=model(x,base,h,link,n,mask)
    loss,gap=objective(logits,y,.35)
    lp=logits.log_softmax(1)
    orig=base.log_softmax(1)
    kl=((orig-lp)*orig.exp()).sum(1).mean()
    with torch.no_grad():
        first=y.gather(1,logits.argmax(1,keepdim=True))
        marginal=-lp.masked_fill(~y,-1.e4).logsumexp(1)
        ref=y.gather(1,base.argmax(1,keepdim=True))
        row=Counter(n=len(idx),nll=float(marginal.sum()),hits=int(first.sum()),base=int(ref.sum()),
                    kl=float(kl)*len(idx),gap=gap*len(idx))
    return loss+.2*kl,row
def metrics(total):
    return {k:round(v/total['n'],7) if k!='n' else v for k,v in total.items()}
@torch.no_grad()
def evaluate(model,data,batch,mode,mask=False):
    model.eval()
    inputs,ctx,_=data
    totals=Counter()
    for n,i in batches(inputs,batch):
        totals.update(step(model,inputs[n],ctx,n,i,mode,mask)[1])
    return metrics(totals)

def fit(args,seed,mode,train,dev,load_time):
    out=args.out/(mode+'-'+str(seed))
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'resume.pt'
    torch.manual_seed(seed)
    cfg=dict(width=args.width,mode=mode)
    model=Adapter(**cfg)
    meta=dict(kind=KIND,config=cfg,scratch=sha(args.initial),backbone=SHA,code=code(),loss=sha(Path(__file__)),
              fit=train[2],dev=dev[2],seed=seed,epochs=args.epochs,batch=args.batch,
              lr=args.lr,parameters=sum(p.numel() for p in model.parameters()),training_int8=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.97),weight_decay=.02,foreach=False)
    history=[];best=math.inf;last=[0.,0.]
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        if state['meta']!=meta:raise ValueError('stale cache')
        model.load_state_dict(state['net']);opt.load_state_dict(state['opt'])
        history=state['history'];last=state['elapsed'];best=state['best']
        print('recovered',mode,seed,len(history),flush=True)
    else:store(out/'initial.safetensors',model.state_dict(),dict(meta,epoch=0))
    t=time.process_time();w=time.monotonic()
    def elapsed():return [last[0]+time.process_time()-t,last[1]+time.monotonic()-w]
    x,ctx,_=train
    for epoch in range(len(history),args.epochs):
        model.train()
        total=Counter()
        opt.param_groups[0]['lr']=args.lr*(.6+.4*math.cos(math.pi*epoch/args.epochs))
        for n,idx in batches(x,args.batch,seed*157+epoch):
            opt.zero_grad(set_to_none=True)
            loss,row=step(model,x[n],ctx,n,idx,mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.7,error_if_nonfinite=True)
            opt.step()
            total.update(row)
        val=evaluate(model,dev,args.batch,mode)
        history.append(dict(epoch=epoch+1,fit=metrics(total),dev=val,times=elapsed()))
        if val['nll']<best:
            best=val['nll']
            store(out/'best.safetensors',model.state_dict(),dict(meta,epoch=epoch+1))
        save_state(ck,dict(net=model.state_dict(),opt=opt.state_dict(),meta=meta,epoch=epoch+1,
                            history=history,elapsed=elapsed(),best=best))
        if (epoch+1)%4==0:print(seed,mode,epoch+1,val,elapsed(),flush=True)
        if epoch+1==args.until:return
    store(out/'final.safetensors',model.state_dict(),dict(meta,epoch=args.epochs))
    info,state=weights(out/'best.safetensors')
    model.load_state_dict(state)
    result=dict(meta=info,history=history,elapsed=elapsed(),load=load_time,dev=evaluate(model,dev,args.batch,mode),
                masked=evaluate(model,dev,args.batch,mode,True),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out/'report.json',result)
    print('done',seed,mode,info['epoch'],result['dev'],flush=True)

def run(args):
    torch.set_num_threads(1)
    t=time.process_time();w=time.monotonic()
    cache=open_db(args.cache,True)
    net=Scratch(args.initial)
    train=dataset(args,'fit',args.count,cache,net)
    dev=dataset(args,'dev',args.validation,cache,net)
    cache.close()
    load_time=[time.process_time()-t,time.monotonic()-w]
    print('loaded',train[2],dev[2],load_time,flush=True)
    for seed in args.seeds:
        for mode in args.modes:fit(args,seed,mode,train,dev,load_time)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','cache','initial','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=600,stop=1190,count=2304,validation=256,width=32,epochs=12,batch=64,until=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.0024)
    p.add_argument('--seeds',nargs='+',type=int,default=[441,724,817])
    p.add_argument('--modes',nargs='+',default=['set','embedding','off'],choices=['set','embedding','off'])
    run(p.parse_args())
