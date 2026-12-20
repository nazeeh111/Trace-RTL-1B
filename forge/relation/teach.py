"""Controlled continuations of one scratch operand policy.

Refutation experiment: hold the exact teacher trajectory fixed and change
only the information visible at each training state. Cost experiment:
hold each action pool and input fixed and change only the target. Do not
run search or query an implementation tool during gradient updates.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,time,random,json,math,sqlite3
import torch
from torch.nn import functional as F
from operand import Policy,Empty
from package import sha,read as checkpoint,store
from adapt_deep import track,save_state
from corpus import read,identity,version
from specification import Solution
from bank import labels
from prior import address,encode
from refute import refute,reveal,initial
from rollout import write,digest

def unpack(body,p):return Solution(tuple(map(tuple,body[0])),tuple(body[1])).verify(p)

def counterexamples(key,p,inc,row,cfg,arm,counters):
    mask=row['known']
    if mask!=initial(p,key,cfg['fraction']):raise ValueError('unexpected sample')
    error=0
    for body in row['wrong']:
        bad=refute(p,unpack(body,reveal(p,mask)))
        if not bad or bad&mask:raise ArithmeticError('invalid refutation')
        error|=bad
    c,r=row['counterexample'],row['random']
    if (c&~error or (c|r)&mask or (c|r)&~p.mask or c.bit_count()!=r.bit_count()
            or error.bit_count()!=row['errors']):raise ArithmeticError('refutation record')
    if not c:return
    # All arms (including the complete teacher) see the same states in
    # the same order. No partial contract is used as evaluation truth.
    known=dict(exact=p.mask,random=mask|r,counterexample=mask|c)[arm]
    q=reveal(p,known)
    inc.verify(q)
    counters.update(tasks=1,revealed=known.bit_count(),witnesses=c.bit_count())
    for x,_,target in labels(p,inc,key):
        yield x,q,set(target),set(),1.

def front(ans,n):
    return {(u*n+v)*5+t for u,v,t in ans.gates if v<n}

def cost_examples(key,p,inc,row,cfg,arm,counters):
    # Each operation available now in any optimal topological order of
    # a preferred program receives mass. Shared actions are never penalized.
    bank=[(inc,row['source'])]+[(unpack(body,p),measure) for body,measure in row['items']]
    if len(bank)<2 or any(min(y)<=0 or not all(map(math.isfinite,y)) for _,y in bank):
        if any(min(y)<0 for _,y in bank):raise ValueError('unverified measurement')
        return
    costs=[a for q,(a,s) in bank]
    nominal=[q.charge() for q,y in bank]
    # Include both ties and reversals. The quantity of training data
    # does not depend on whether a particular label source was decisive.
    n=len(p.inputs)
    actions=[front(q,n) for q,y in bank]
    if not all(actions) or len({frozenset(t) for t in actions})==1:return
    counters.update(tasks=1,programs=len(bank),decisive=int(min(costs)<max(costs)),
                    wins=int(min(costs)<costs[0]),reverse=int(costs[nominal.index(min(nominal))]>min(costs)))
    scores=dict(imitate=[0]+[1]*(len(bank)-1),nominal=nominal,mapped=costs)[arm]
    best=min(scores)
    target=set().union(*(t for t,s in zip(actions,scores) if s==best))
    avoid=set().union(*actions)-target
    if arm=='mapped':weight=.09 if not avoid else 1.+3.*(max(costs)-best)/max(costs)
    elif arm=='nominal':weight=.09 if not avoid else 1.+3.*(max(nominal)-best)/max(nominal)
    else:weight=1.
    counters['ranked']+=int(bool(avoid))
    yield p.inputs,p,target,avoid,weight

def dataset(args):
    path=args.records
    summary=json.loads((path/'report.json').read_text())
    meta=summary['meta']
    verify=sha(args.initial)
    cfg=meta['cfg' if args.task=='refute' else 'settings']
    if meta['policy' if args.task=='refute' else 'initial']!=verify:raise ValueError('different initial policy')
    records=json.loads((path/('labels.json' if args.task=='refute' else 'training.json')).read_text())
    if not records or digest(records)!=summary['labels']:raise ValueError('damaged labels')
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as db:
        if db.execute('select code from meta').fetchone()!=(version(),):raise ValueError('source version')
        available={key:row for key,kind,row in db.execute(
            "select id,kind,body from examples where fold='fit' and seed>=? and seed<? order by id limit ?",
            (cfg['start'],cfg['stop'],cfg['count'])) if kind not in ('mix','blend')}
    if digest(list(available))!=meta['fit'] or not records.keys()<=available.keys():
        raise ValueError('training split mismatch')
    data=[(key,*read(available[key]),records[key]) for key in sorted(records)]
    if not all(identity(p)==key for key,p,_,_ in data):raise ArithmeticError('stale task')
    return data,cfg,summary['labels']

@torch.no_grad()
def prepare(args,data,cfg,model,arm):
    counters=Counter()
    groups=defaultdict(list)
    transform=counterexamples if args.task=='refute' else cost_examples
    for key,p,inc,row in data:
        for x,q,a,b,w in transform(key,p,inc,row,cfg,arm,counters):
            if not a or a&b:raise ValueError('invalid supervision')
            groups[len(x)].append((x,q,a,b,w))
    blocks={}
    for n,sample in sorted(groups.items()):
        chunks=[]
        ix={int(k):i for i,k in enumerate(address(n))}
        for offset in range(0,len(sample),128):
            rows=sample[offset:offset+128]
            features=torch.from_numpy(encode([(r[0],r[1]) for r in rows],Empty()))
            plus=torch.zeros(features.shape[:2],dtype=torch.bool)
            minus=torch.zeros_like(plus)
            for j,(_,_,a,b,_) in enumerate(rows):
                plus[j,[ix[u] for u in sorted(a)]]=True
                if b:minus[j,[ix[u] for u in sorted(b)]]=True
            strength=torch.tensor([r[-1] for r in rows])
            reference=model(features,n).log_softmax(1)
            chunks.append((features,plus,minus,strength,reference))
        blocks[n]=tuple(torch.cat(t) for t in zip(*chunks,strict=True))
        counters.update(states=len(sample),tokens=2*n*len(sample),actions=len(ix)*len(sample))
    if not blocks:raise ValueError('empty training data')
    return counters,blocks

def schedule(groups,count,seed):
    generator=torch.Generator().manual_seed(seed)
    order=[(n,ix) for n,block in groups.items()
           for ix in torch.randperm(len(block[0]),generator=generator).split(count)]
    random.Random(seed).shuffle(order)
    return order

def loss(net,n,block,idx,anchor):
    x,plus,minus,strength,original=[z[idx] for z in block]
    lp=net(x,n).log_softmax(1)
    def total(m):return lp.masked_fill(~m,-1.e4).logsumexp(1)
    pos=total(plus)
    neg=total(minus)
    kl=(original.exp()*(original-lp)).sum(1)
    cost=-pos+.5*F.softplus(.4+neg-pos)
    return (strength*cost).sum()/strength.sum()+anchor*kl.mean()

def train(args,header,arm,seed,blocks,stats,labels_sha,prep):
    t=time.process_time();w=time.monotonic()
    dest=args.out/f'{arm}-{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    net=Policy(args.initial).net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.015,foreach=False)
    hp={k:getattr(args,k) for k in ('batch','lr','anchor','epochs','task')}
    info=dict(header,adaptation=dict(arm=arm,seed=seed,labels=labels_sha,settings=hp,
                 base=sha(args.initial),training=sha(Path(__file__))))
    ck=dest/'resume.pt'
    history=[];previous=[0.,0.]
    if ck.exists():
        state=torch.load(ck,weights_only=True,map_location='cpu')
        if state['meta']!=info:raise ValueError('incompatible training state')
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        history=state['history'];previous=state['duration']
        print('recovered',arm,seed,len(history),flush=True)
    def duration():return [previous[0]+time.process_time()-t,previous[1]+time.monotonic()-w]
    for epoch in range(len(history),args.epochs):
        steps=schedule(blocks,args.batch,seed*197+epoch)
        total=0.
        for i,(n,ix) in enumerate(steps):
            lr=args.lr*(.58+.42*math.cos(math.pi*(epoch+i/len(steps))/args.epochs))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            val=loss(net,n,blocks[n],ix,args.anchor)
            val.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=float(val.detach())*len(ix)
        history.append(dict(epoch=epoch+1,loss=round(total/stats['states'],6),steps=len(steps),time=duration()))
        save_state(ck,dict(meta=info,model=net.state_dict(),optimizer=opt.state_dict(),history=history,duration=duration()))
        print(arm,seed,history[-1],flush=True)
        if args.until==epoch+1:return
    output=store(dest/'final.safetensors',net.state_dict(),info)
    report=dict(weights=output,config=info,stats=stats,history=history,prepare=prep,
                cpu_wall=duration(),peak_kib=track())
    write(dest/'results.json',report)

def main(args):
    torch.set_num_threads(1)
    if min(args.batch,args.epochs,args.lr)<=0:raise ValueError('schedule')
    header,_=checkpoint(args.initial)
    net=Policy(args.initial).net
    if net.mode!='scratch':raise ValueError('scratch policy required')
    data,cfg,key=dataset(args)
    arms=['exact','random','counterexample'] if args.task=='refute' else ['imitate','nominal','mapped']
    for arm in (args.arms or arms):
        if arm not in arms:raise ValueError('training arm')
        t=time.process_time();w=time.monotonic()
        stats,blocks=prepare(args,data,cfg,net,arm)
        preparing=[time.process_time()-t,time.monotonic()-w]
        print(arm,stats,'preprocessing',preparing,flush=True)
        for seed in args.seeds:
            train(args,header,arm,seed,blocks,stats,key,preparing)
        del blocks

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['refute','cost'])
    for k in ('source','records','initial','out'):p.add_argument(k,type=Path)
    p.add_argument('--arms',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,default=[101,404,607])
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--lr',type=float,default=.00025)
    p.add_argument('--anchor',type=float,default=.5)
    p.add_argument('--until',type=int,default=0)
    main(p.parse_args())
