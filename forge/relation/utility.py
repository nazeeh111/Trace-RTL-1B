"""Counterfactual imitation from paired programs in the observed circuit.

The starting checkpoint is common. One arm imitates original implementations,
one uses shorter verified programs, one compares real technology costs.
No gradients or labels from the CPU benchmarks or mixed families enter here.
"""
from pathlib import Path
import torch,numpy as np
import hashlib,json,sqlite3,argparse,resource,time,random
from collections import Counter,defaultdict
from specification import Solution,ROOT
from corpus import read,identity,version
from deep import Policy,code
from package import store,sha
from prior import encode,address

def examples(source,coach,measurement):
    records=json.loads(measurement.read_text())
    rows={}
    with sqlite3.connect(f'file:{coach}?mode=ro',uri=True) as db:
        for key,body in db.execute('select id,answer from replay where answer is not null order by id'):
            rows[key]=json.loads(body)
    if set(rows)!=set(records):raise ValueError('incomplete measurements')
    meta=json.loads(measurement.with_name('report.json').read_text())['settings']
    payload=hashlib.sha256(json.dumps({k:{'cheaper':v} for k,v in rows.items()},sort_keys=True).encode()).hexdigest()
    if payload!=meta['identity'] or not meta['timed']:raise ValueError('unmatched timing data')
    with sqlite3.connect(f'file:{source}?mode=ro',uri=True) as db:
        if db.execute('select code from meta').fetchone()!=(version(),):raise ValueError('corpus')
        for key,body in rows.items():
            src,fold,kind,seed=db.execute('select body,fold,kind,seed from examples where id=?',(key,)).fetchone()
            if fold!='fit' or kind in ('mix','blend'):raise ValueError('contaminated fit')
            p,orig=read(src)
            q=Solution(tuple(map(tuple,body[0])),tuple(body[1])).verify(p)
            if identity(p)!=key or q.charge()>=orig.charge():raise ValueError('invalid teacher')
            metrics=records[key]
            c0,s0=metrics['source'];c1,s1=metrics['cheaper']
            if s0 is None or s1 is None or min(s0,s1)<0 or min(c0,c1)<=0:continue
            yield p,orig,q,c0,c1,seed

def frontier(plan,n,ix):
    return {ix[(u*n+v)*5+k] for u,v,k in plan.gates if v<n}

@torch.no_grad()
def prepare(args):
    model=Policy(args.initial,args.decoder)
    if model.net.mode!='off':raise ValueError('requires fixed local residual')
    raw=defaultdict(list)
    stats=Counter()
    for p,a,b,c0,c1,seed in examples(args.source,args.coach,args.measurement):
        stats['total']+=1
        stats['win' if c1<c0 else 'loss' if c0<c1 else 'tie']+=1
        n=len(p.inputs)
        index={x:i for i,x in enumerate(address(n))}
        left=frontier(a,n,index)
        right=frontier(b,n,index)
        if not left or not right:continue
        if left==right:continue
        stats['frontiers']+=1
        stats['decisive']+=int(c1!=c0)
        stats['separable']+=int(bool(left-right and right-left))
        raw[n].append((p,left,right,c0,c1,a.charge(),b.charge()))
    batches=[]
    for n,items in sorted(raw.items()):
        for i in range(0,len(items),args.batch):
            part=items[i:i+args.batch]
            obs=torch.from_numpy(encode([(p.inputs,p) for p,*_ in part],model.decoder))
            score=model.net.score(obs.flatten(0,1),None,None).reshape(obs.shape[:2])
            labels=torch.zeros((2,*obs.shape[:2]),dtype=torch.bool)
            for k,(_,a,b,*_) in enumerate(part):
                labels[0,k,sorted(a)]=True;labels[1,k,sorted(b)]=True
            values=torch.tensor([z[3:] for z in part],dtype=torch.float32)
            batches.append((obs,score.log_softmax(1),labels,values))
    if not batches:raise ValueError('missing pairs')
    return dict(stats),batches

def criterion(net,batch,arm,anchor):
    obs,before,labels,values=batch
    z=net.score(obs.flatten(0,1),None,None).reshape(obs.shape[:2])
    logits=z.log_softmax(1)
    c0,c1,a,b=values.T
    if arm=='cost':
        original=c0<=c1
        weight=torch.where(c0==c1,.05,1.+3.*(c1-c0).abs()/torch.maximum(c0,c1))
    else:
        original=torch.full((len(obs),),arm=='imitate',dtype=torch.bool)
        weight=1.+3.*(a-b)/a
    old,new=labels
    want=torch.where(original[:,None],old,new)
    other=torch.where(original[:,None],new,old)
    def mass(mask):return logits.masked_fill(~mask,-1.e4).logsumexp(1)
    likelihood=-mass(want)
    pos=want&~other;neg=other&~want
    comparable=pos.any(1)&neg.any(1)
    ranking=torch.nn.functional.softplus(.4-mass(pos)+mass(neg))*comparable
    reg=(before.exp()*(before-logits)).sum(1)
    return (weight*(likelihood+.6*ranking)).sum()/weight.sum()+anchor*reg.mean()

def train(args):
    torch.set_num_threads(1)
    begin=time.monotonic();t=time.process_time()
    stats,batches=prepare(args)
    print('training',stats,'batches',len(batches),'preprocessing cpu',round(time.process_time()-t,4),flush=True)
    from package import read as load
    header,_=load(args.initial)
    for arm in ['imitate','nominal','cost']:
        for seed in args.seeds:
            dest=args.out/f'{arm}-{seed}';dest.mkdir(exist_ok=True,parents=True)
            meta=dict(header,correction=dict(arm=arm,seed=seed,lr=args.lr,epochs=args.epochs,
                      batch=args.batch,anchor=args.anchor,initial=sha(args.initial),
                      measurements=sha(args.measurement),program=sha(Path(__file__))))
            torch.manual_seed(seed)
            net=Policy(args.initial,args.decoder).net.train()
            opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01)
            state=dest/'resume.pt'
            history=[]
            if state.exists():
                snap=torch.load(state,weights_only=True,map_location='cpu')
                if meta!=snap['meta']:raise ValueError('incompatible resume')
                net.load_state_dict(snap['net']);opt.load_state_dict(snap['opt'])
                history=snap['history']
            for epoch in range(len(history),args.epochs):
                random_order=list(range(len(batches)))
                random.Random(seed*295+epoch).shuffle(random_order)
                val=0.
                for idx in random_order:
                    opt.zero_grad(set_to_none=True)
                    loss=criterion(net,batches[idx],arm,args.anchor)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    val+=float(loss.detach())
                history.append(round(val/len(batches),6))
                tmp=state.with_suffix('.part')
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),meta=meta,history=history),tmp)
                tmp.replace(state)
            digest=store(dest/'final.safetensors',net.state_dict(),meta)
            row=dict(meta=meta,stats=stats,history=history,sha=digest,
                     cumulative_cpu=round(time.process_time()-t,3),cumulative_wall=round(time.monotonic()-begin,3),
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            (dest/'results.json').write_text(json.dumps(row,indent=2)+'\n')
            print(arm,seed,history,row['cumulative_cpu'],digest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','coach','measurement','decoder','initial','out'):p.add_argument(k,type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[101,404,607])
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--anchor',type=float,default=.75)
    train(p.parse_args())
