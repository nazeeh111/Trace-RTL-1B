"""Distill complete address assignments and the cost of finishing them.

The neural output is a rectangular assignment, not an index into a
portfolio. Evaluation executes its actual program, including decoding.
"""
from assembler import (Assembler,assign,features,signature,Path,torch,F,np,
                       sha,check,Domain,score,save,restore)
from address import config,read,fetch,raw,restore as table,finish
from tablegen import write
from feedback import database
from apprentice import store_state
from collections import defaultdict,Counter
import argparse
import random
import time
import resource


def identity():
    return sha(Path(__file__).read_bytes()+signature().encode())


def make_example(t,record,mode):
    d=Domain(t)
    x,y,m=features(d)
    base=record['default'][0]
    a=record['events']
    key=record['best']
    dense=a[0]['score']
    check(tuple(a[0]['codes'])==tuple(range(d.count)) and a[key]['score']==min(r['score'] for r in a),'teacher')
    target=a[key]
    if mode=='initial':target=a[record['anchor']]
    if mode=='shuffled':
        rng=random.Random('permuted-actor'+t.digest())
        target=rng.choice(a)
    if mode=='binary':target=a[0]
    z=np.zeros(d.size,np.int64)
    z[:d.count]=target['codes']
    log_gain=np.log((1+base)/(1+target['score']))
    value=np.array([np.clip(log_gain,-2,2),np.log1p(base)/10.],np.float32)
    weight=np.float32(1+2*min(2,max(0,np.log((1+dense)/(1+target['score'])))))
    return (x.astype(np.float16),y.astype(np.float16),m,z,value,weight)


def source(db,book,part,limit,mode):
    groups=defaultdict(list)
    meta=[]
    domains=[]
    size=0
    for row in book['parts'][part][:limit]:
        example=fetch(db,row)
        check(example is not None,'incomplete teacher ledger '+str(len(meta)))
        t=table(row)
        x=make_example(t,example,mode)
        size+=x[0].shape[0]**2
        if part=='selection':domains.append((Domain(t),example))
        groups[len(x[2])].append((len(meta),x))
        meta.append([row['hash'],sha(raw({k:v for k,v in example.items() if k!='seconds'}))])
    check(meta,'empty')
    return groups,domains,dict(records=len(meta),digest=sha(raw(meta)),sites=size)


def batches(groups,seed,budget):
    rng=random.Random(seed)
    agenda=[]
    for n in sorted(groups):
        pool=groups[n].copy()
        if seed is not None:rng.shuffle(pool)
        count=min(64,max(1,budget//(n*n)))
        for i in range(0,len(pool),count):agenda.append(pool[i:i+count])
    if seed is not None:rng.shuffle(agenda)
    for block in agenda:
        ids,data=zip(*block)
        x,y,m,z,v,w=[torch.from_numpy(np.stack(rows)) for rows in zip(*data,strict=True)]
        yield ids,x.float(),y.float(),m,z,v,w


def objective(p,value,aux,m,z,v,w):
    def loss(logs):
        row=-logs.gather(2,z[:,:,None]).squeeze(-1)
        return ((row*m).sum(1)/m.sum(1)*w).mean()
    term=loss(p)
    for q in aux:term=term+.1*loss(q.log_softmax(-1))
    return term+.4*F.smooth_l1_loss(value,v,beta=.15)


@torch.no_grad()
def measure(net,data,budget,prove=False):
    net.eval()
    groups,domains,_=data
    stats=Counter()
    logs=[]
    for ids,x,y,m,z,v,w in batches(groups,None,budget):
        logits,p,value,aux=net(x,y,m)
        check(torch.isfinite(p).all() and torch.isfinite(value).all(),'nonfinite')
        for j,i in enumerate(ids):
            d,r=domains[i]
            codes=assign(p[j,:d.count].numpy()).tolist()
            cost,plan,decode,depth=score(d,codes)
            if prove:
                graph=d.build(codes,plan)
                logs.append([r['record']['hash'],codes,plan,sha(graph.binary()),cost,value[j].tolist()])
            base=r['default'][0]
            oracle=r['events'][r['best']]['score']
            comparison=r['events'][0]['score']
            all_known={tuple(x['codes']) for x in r['events']}
            direct=np.array(codes)
            pref=float(value[j,0])>0.
            novel=tuple(codes) not in all_known
            stats.update(cases=1,bits=d.count,agree=int((direct==z[j,:d.count].numpy()).sum()),
                         cheaper=int(cost<base),larger=int(cost>base),new=int(novel),
                         new_cheaper=int(novel and cost<base),new_record=int(cost<min(base,oracle)),
                         dense_wins=int(cost<comparison),dense_loss=int(cost>comparison),
                         excess=float((cost-oracle)/(1.+oracle)),
                         retained=max(0,1-cost/max(base,1)),raw=1-cost/max(base,1),
                         predicted=(1-cost/max(base,1)) if pref else 0.,
                         ceiling=max(0,1-oracle/max(base,1)),dense=max(0,1-comparison/max(base,1)))
    for k in ('excess','retained','raw','predicted','ceiling','dense'):stats[k]/=stats['cases']
    stats['accuracy']=stats['agree']/stats['bits']
    check(stats['cases']==len(domains),'lost domains')
    return dict(stats),sorted(logs)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tick=time.process_time()
    begin=time.monotonic()
    a.out.mkdir(exist_ok=True,parents=True)
    book=read(a.book)
    db=database(a.db,config(book,a.search,a.teacher))
    train=source(db,book,'train',a.count,a.target)
    dev=source(db,book,'selection',a.val,'best')
    net=Assembler(a.width,a.layers,a.blind)
    opt=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.008)
    spec=dict(parameters=sum(v.numel() for v in net.parameters()),network=net.cfg,
              version=identity(),train=train[2],validation=dev[2],seed=a.seed,target=a.target,
              budget=a.budget,rate=a.rate,epochs=a.epochs,search=a.search,teacher=a.teacher)
    name=lambda x:a.out/(x+'.safetensors')
    cp=a.out/'resume.pt'
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        check(state['config']==spec,'training contract')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        report=state['results']
        winner=state['winner']
        offset=report['cpu']
        wall=report['wall']
    else:
        offset=wall=0.
        winner=None
        report=dict(spec=spec,initial=save(net,name('initial'),dict(spec=spec,epoch=0)),
                    cpu=0.,wall=0.,peak_kib=0,gpu_seconds=0,index=0,epochs=[])
    first=len(report['epochs'])
    print('fit',spec['parameters'],train[2],dev[2],first,flush=True)
    for epoch in range(first,min(a.until or a.epochs,a.epochs)+1):
        net.train()
        losses=0.
        if epoch:
            for ids,x,y,m,z,v,w in batches(train[0],a.seed+epoch,a.budget):
                opt.zero_grad(set_to_none=True)
                logits,p,value,aux=net(x,y,m)
                loss=objective(p,value,aux,m,z,v,w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses+=float(loss.detach())*len(ids)
        summary,_=measure(net,dev,a.budget)
        summary['loss']=losses/train[2]['records']
        if winner is None or summary['excess']<report['epochs'][report['index']]['excess']:
            report.update(index=epoch,best=save(net,name('best'),dict(spec=spec,epoch=epoch)))
            winner={k:v.clone() for k,v in net.state_dict().items()}
        report['epochs'].append(summary)
        report.update(cpu=time.process_time()-tick+offset,wall=time.monotonic()-begin+wall,
                      peak_kib=max(report['peak_kib'],resource.getrusage(0).ru_maxrss))
        store_state(cp,dict(config=spec,results=report,winner=winner,net=net.state_dict(),opt=opt.state_dict()))
        print(epoch,summary['cheaper'],summary['new_cheaper'],round(summary['retained'],5),
              round(summary['excess'],5),round(summary['accuracy'],5),round(report['cpu'],4),
              report['peak_kib'],flush=True)
    if len(report['epochs'])<=a.epochs:return
    report['final']=save(net,name('final'),dict(spec=spec,epoch=a.epochs))
    net,info=restore(name('best'))
    report['int8']=save(net,name('int8'),info['training'],True)
    q,_=restore(name('int8'))
    report['quantized'],records=measure(q,dev,a.budget,True)
    write(a.out/'int8.json.gz',records)
    report.update(total_cpu=time.process_time()-tick+offset,total_wall=time.monotonic()-begin+wall)
    write(a.out/'report.json',report)
    print('selected',report['index'],report['best'],report['quantized'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for x in ['book','db','out']:p.add_argument(x,type=Path)
    for k,v in dict(count=1392,val=140,seed=2371,teacher=217,search=96,budget=12288,
                    width=24,layers=2,epochs=20,rate=.002,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--target',choices=['best','initial','binary','shuffled'],default='best')
    p.add_argument('--blind',action='store_true')
    run(p.parse_args())
