"""Supervised regret learning for shared divisors, with restartable optimizer."""
from incidence import describe,join,torch,F,code,KIND,Value,Policy,store,np
from divide import moves,load,token,FOLDS,reduce_pair
from pathlib import Path
from collections import Counter
from hashlib import sha256
import math,random,sqlite3,json,time,argparse,resource

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def batches(rows,batch):
    pack=[]
    for family,tag,state,values in rows:
        act=list(moves(state))
        if len(act)!=len(values):raise ValueError('action labels')
        source=[p.bit_count()-1 for i,j,p in act]
        strict=max(v for v,k in zip(values,source,strict=True) if k==max(source))<max(values)
        targets=[float(v-max(values)) for v in values]
        pack.append((describe(state,act),targets,strict))
        if len(pack)==batch:
            yield make(pack)
            pack=[]
    if pack:yield make(pack)

def make(pack):
    desc,val,strict=zip(*pack,strict=True)
    return join(desc),torch.tensor([v for row in val for v in row]),torch.tensor(strict)

def sum_group(values,idx,b):
    return values.new_zeros(b).index_add_(0,idx,values)

def normalize(values,idx,b):
    peak=values.new_full((b,),-torch.inf).scatter_reduce_(0,idx,values,reduce='amax')
    v=values-peak[idx]
    return v-sum_group(v.exp(),idx,b)[idx].log()

def objective(model,part,mask=False):
    inputs,y,strict=part
    group,n,b=inputs[-3:]
    score=model(*inputs,mask=mask)
    # Learn future reward (excluding the common, unknown state optimum)
    # as well as the distribution over equally optimal contractions.
    desirability=normalize(y*5.,group,b)
    distribution=normalize(score*5.,group,b)
    kl=sum_group(desirability.exp()*(desirability-distribution),group,b)
    gap=F.smooth_l1_loss(score,y,beta=.5,reduction='none')
    mean=sum_group(gap,group,b)/sum_group(torch.ones_like(y),group,b)
    loss=((kl+.7*mean)*(1.+strict.float())).mean()
    return loss,score.detach()

@torch.inference_mode()
def evaluate(model,parts,mask=False):
    model.eval()
    totals=Counter()
    for part in parts:
        inputs,y,strict=part
        group,n,b=inputs[-3:]
        loss,scores=objective(model,part,mask)
        sizes=group.bincount()
        offset=sizes.cumsum(0)-sizes
        def rank(s):
            # First maximum, same stable pair order as the policy.
            top=s.new_full((b,),-torch.inf).scatter_reduce_(0,group,s,reduce='amax')
            ix=torch.arange(len(s))
            selected=torch.where(top[group]==s,ix,len(s))
            return y[ix.new_full((b,),len(s)).scatter_reduce_(0,group,selected,reduce='amin')]
        picked=rank(scores)
        naive=rank(inputs[0][::2,0])
        totals.update(n=b,loss=b*float(loss),correct=int((picked==0).sum()),
             greedy=int((naive==0).sum()),regret=-float(picked.sum()),greedy_regret=-float(naive.sum()),
             traps=int(strict.sum()),escaped=int(((picked==0)&strict).sum()),edges=len(group),
             better=int((picked>naive).sum()),worse=int((picked<naive).sum()))
    n=totals['n']
    return dict(totals,loss=round(totals['loss']/n,7),optimal=round(totals['correct']/n,7),
                mean=round(totals['regret']/n,7))

def dataset(path,batch):
    t=time.process_time();w=time.monotonic()
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        key,per,budget=db.execute('select * from info').fetchone()
        if key!=token():raise ValueError('teacher code changed')
        logs=db.execute('select family,lo,hi,stats,cpu,wall from done order by family,lo').fetchall()
        if set((f,lo,hi) for f,lo,hi,*_ in logs)!={(f,k,min(k+100,per)) for members in FOLDS.values() for f in members for k in range(0,per,100)}:
            raise ValueError('incomplete labels')
        stats={}
        for f,lo,hi,record,cp,wa in logs:
            stats.setdefault(f,Counter()).update(json.loads(record))
            stats[f].update(cpu=cp,wall=wa)
        rows=load(db)
    grouped={};record=sha256()
    for fold,family,ident,x,y in rows:
        if family not in FOLDS[fold]:raise ValueError('split')
        record.update(str((fold,family,ident,x,y)).encode())
        grouped.setdefault(fold,[]).append((family,ident,x,y))
    random.Random(332).shuffle(grouped['fit'])
    data={k:list(batches(v,batch)) for k,v in grouped.items()}
    elapsed=[time.process_time()-t,time.monotonic()-w]
    return data,dict(manifest=record.hexdigest(),labels=stats,teacher=token(),per=per,budget=budget,
                     preparation=elapsed,n={k:len(v) for k,v in grouped.items()})

def train(args,seed,mode,parts,summary):
    torch.manual_seed(seed)
    where=args.out/(mode+'-'+str(seed))
    where.mkdir(parents=True,exist_ok=True)
    config=dict(width=args.width,rounds=args.rounds if mode!='local' else 0,context=mode!='pair')
    meta=dict(kind=KIND,features=code(),seed=seed,mode=mode,steps=args.epochs,batch=args.batch,lr=args.lr,
              training=sha256(Path(__file__).read_bytes()).hexdigest(),manifest=summary['manifest'],
              precision='float32',config=config)
    state=where/'recovery.pt'
    report=where/'report.json'
    if report.exists():
        if json.loads(report.read_text())['meta']!=meta:raise ValueError('existing model')
        return True
    model=Value(**config)
    optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.008)
    book=dict(meta=meta,parameters=sum(w.numel() for w in model.parameters()),epochs=[],resources=summary)
    t=time.process_time();w=time.monotonic()
    best=(math.inf,math.inf)
    base=[0.,0.]
    if state.exists():
        s=torch.load(state,map_location='cpu',weights_only=True)
        if s['book']['meta']!=meta:raise ValueError('recovery mismatch')
        model.load_state_dict(s['model']);optim.load_state_dict(s['optim'])
        book=s['book'];best=s['best'];base=s['elapsed']
        torch.set_rng_state(s['rng'])
        print('recovered',mode,seed,len(book['epochs']),flush=True)
    else:book['initial']=store(where/'initial.safetensors',model.state_dict(),dict(meta,epoch=0))
    def elapsed():return [base[0]+time.process_time()-t,base[1]+time.monotonic()-w]
    def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start=len(book['epochs'])
    for epoch in range(start,args.epochs):
        model.train()
        rate=args.lr*(.15+.85*.5*(1.+math.cos(math.pi*epoch/args.epochs)))
        for g in optim.param_groups:g['lr']=rate
        train=parts['fit'].copy()
        random.Random(seed+epoch*2053).shuffle(train)
        losses=0.
        for part in train:
            optim.zero_grad(set_to_none=True)
            val,_=objective(model,part)
            val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            losses+=val.item()
        dev=evaluate(model,parts['dev'])
        metric=(dev['regret'],dev['loss'])
        if metric<best:
            best=metric
            book['best']=store(where/'best.safetensors',model.state_dict(),dict(meta,epoch=epoch+1))
            book['selected']=epoch+1
        stats=dict(epoch=epoch+1,lr=rate,loss=losses/len(train),dev=dev,elapsed=elapsed(),peak=rss())
        book['epochs'].append(stats)
        print(mode,seed,epoch+1,dev['mean'],dev['optimal'],dev['escaped'],round(stats['elapsed'][0],2),rss(),flush=True)
        tmp=state.with_suffix('.new')
        torch.save(dict(book=book,model=model.state_dict(),optim=optim.state_dict(),best=best,
                        rng=torch.get_rng_state(),elapsed=elapsed()),tmp)
        tmp.replace(state)
        if epoch+1==args.until:return False
    book['final']=store(where/'final.safetensors',model.state_dict(),dict(meta,epoch=args.epochs))
    for name,q8,mask in [('float',False,False),('int8',True,False),('mask',False,True)]:
        test=Policy(where/'best.safetensors',int8=q8)
        book[name]=evaluate(test.net,parts['mixed'],mask)
    book['peak_kib']=rss()
    book['elapsed']=elapsed()
    book['actions_per_s']=args.epochs*sum(len(v[1]) for v in parts['fit'])/book['elapsed'][0]
    save(report,book)
    print('mixed',mode,seed,book['float'],flush=True)
    return True

def main(args):
    torch.set_num_threads(1)
    data,stats=dataset(args.data,args.batch)
    print('corpus',stats['n'],stats['manifest'],stats['preparation'],flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            if not train(args,seed,mode,data,stats):return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['data','out']:p.add_argument(name,type=Path)
    for name,v in dict(epochs=12,batch=96,width=32,rounds=1,until=0).items():p.add_argument('--'+name,type=int,default=v)
    p.add_argument('--seeds',type=int,nargs='+',default=[71,508,871])
    p.add_argument('--modes',choices=['shared','pair','local'],nargs='+',default=['shared','pair','local'])
    p.add_argument('--lr',type=float,default=.0025)
    main(p.parse_args())
