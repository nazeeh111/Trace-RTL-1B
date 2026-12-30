"""Train over rewirings applied only after family and parent splitting.

Hidden correspondence recovery, switch expenditure, and realized circuit
cost are separate quantities. Only the latter two are used for the
self-supervised controls. No names or reference RTL reach the network.
"""
from transport_net import (torch,nn,F,np,check,Match,save,load,Path,raw,artificial,assign,
                           code as architecture,observe,expected_terms,transport,sha,Puzzle,Counter)
from fold import read,restore,realize,ROOT
import time,random,argparse,resource,math,json


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


def parents(data,limit):
    table=read(data)
    fit=table['parts']['train']
    unique={e['fingerprint'] for part in table['parts'].values() for e in part}
    check(len(unique)==sum(map(len,table['parts'].values())),'duplicate parent')
    check(len(fit)==1392 and limit<=len(fit),'parent count')
    fit=fit[:limit]
    return [r for i,r in enumerate(fit) if i%17],[r for i,r in enumerate(fit) if i%17==0]


def checkpoint(path,data):
    tmp=path.with_suffix('.part')
    torch.save(data,tmp)
    tmp.replace(path)


def write(path,body):
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(raw(body))
    tmp.replace(path)


def recover(y,score):
    return (F.cross_entropy(score,y)+F.cross_entropy(score.T,y.argsort()))*.5


def sample(row,i,seed,mode):
    v=int(sha(raw([row['hash'],i,seed]))[:15],16)
    t=restore(row)
    if mode=='unmodified':
        return Puzzle(t,v%t.selectors),None
    return artificial(t,v)


def step(net,case,a,training,stats):
    p,y=case
    d=observe(p)
    z,prio=net(d)
    xloss=[]
    expected=[]
    if y is not None:
        ans=torch.tensor(y,dtype=torch.long)
        for x in z:xloss.append(recover(ans,x))
    prob=transport(z[-1])
    estimate=expected_terms(d,prob)
    norm=max(1.,min(d.n*len(p.left),2*d.n))
    perm=assign(z[-1].detach().numpy())
    identity=np.arange(d.n)
    cost=p.price(perm)
    baseline=p.price(identity)
    stats.update(n=1,columns=d.n,prior=baseline,actual=cost,success=int(cost<baseline),
                 failures=int(cost>baseline),active=int(not np.array_equal(identity,perm)))
    if y is not None:
        stats.update(matches=int((perm==y).sum()),oracle=p.price(y))
    # Avoid treating the generative inverse as a quality label.
    loss=0.*prio
    if a.loss in ('pretext','both','trajectory'):
        check(y is not None,'pretext label')
        loss=loss+.8*xloss[-1]+.2*torch.stack(xloss).mean()
    if a.loss!='pretext':
        loss=loss+.75*estimate/norm
    if a.loss=='trajectory' and training:
        # Measure three full programs, with no veto on the intermediate
        # cost. Pick at a common pivot and include all emitted output gates.
        proposals=(perm,identity,y,p.cost(4)[0])
        records={}
        for order in proposals:
            item=tuple(order.tolist())
            if item in records:continue
            _,result=realize(p.t,[p.action(order)])
            records[item]=result['price']
        goal=min(records.values())
        winners=[o for o,c in records.items() if c==goal]
        target=torch.stack([recover(torch.tensor(k),z[-1]) for k in winners]).mean()
        difference=(records[tuple(identity)]-records[tuple(perm)])/max(records[tuple(identity)],1)
        loss=loss+target+F.smooth_l1_loss(prio,prio.new_tensor(difference*8.))
        stats.update(trials=len(records),changed=int(goal<records[tuple(y)]),
                  through_growth=int(any(p.price(np.asarray(k))>baseline for k in winners) and
                                     goal<records[tuple(identity)]))
    return loss


def one(net,optim,rows,i,a,training):
    net.train(training)
    rows=list(rows)
    if training:random.Random(a.seed*71+i).shuffle(rows)
    stats=Counter()
    total=0.
    for pos in range(0,len(rows),a.batch):
        chunk=rows[pos:pos+a.batch]
        if training:optim.zero_grad(set_to_none=True)
        for row in chunk:
            with torch.set_grad_enabled(training):
                case=sample(row,i if training else -1,a.seed,a.loss if training else 'pretext')
                loss=step(net,case,a,training,stats)
                if training:(loss/len(chunk)).backward()
                total+=float(loss.detach())
        if training:
            nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            optim.step()
    check(stats['n']==len(rows) and math.isfinite(total),'training metric')
    return dict(**stats,loss=total/len(rows))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    check(1<=a.batch<=128 and 1<=a.epochs<=80 and 40<=a.limit<=1392,'schedule')
    t=time.process_time()
    w=time.monotonic()
    train,val=parents(a.data,a.limit)
    net=Match(width=a.width,depth=a.depth,mode=a.mode)
    config={k:v for k,v in vars(a).items() if k not in ('out','data','stop')}
    config.update(code=code(),model=architecture(),manifest=sha(a.data.read_bytes()),
                  parameters=sum(q.numel() for q in net.parameters()),
                  parents=[len(train),len(val)])
    key=sha(raw(config))
    a.out.mkdir(exist_ok=True,parents=True)
    print('training',key,a.mode,a.loss,len(train),len(val),config['parameters'],flush=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
    file=a.out/'resume.pt'
    history=[]
    best=None
    if file.exists():
        rec=torch.load(file,map_location='cpu',weights_only=True)
        check(rec['hash']==key,'checkpoint')
        net.load_state_dict(rec['net'])
        optimizer.load_state_dict(rec['optimizer'])
        history,best=rec['history'],rec['best']
    else:save(net,a.out/'initial.safetensors',dict(config=config,epoch=-1))
    for j in range(len(history),a.epochs):
        for group in optimizer.param_groups:group['lr']=.0003+.0017*math.cos(.5*math.pi*j/a.epochs)**2
        fit=one(net,optimizer,train,j,a,True)
        valid=one(net,optimizer,val,j,a,False)
        # Use the same criterion for every arm, including the one with
        # no hidden-matching labels. Selection is within the training split.
        score=(-valid['actual'],valid['success']-valid['failures'])
        if best is None or score>best[0]:
            best=(score,j)
            for name in ('best','int8'):
                save(net,a.out/(name+'.safetensors'),dict(config=config,epoch=j),name=='int8')
        entry=dict(train=fit,valid=valid,cpu=time.process_time()-t,wall=time.monotonic()-w,
                   gpu_seconds=0,rss_kib=resource.getrusage(0).ru_maxrss)
        history.append(entry)
        checkpoint(file,dict(hash=key,history=history,best=best,net=net.state_dict(),optimizer=optimizer.state_dict()))
        write(a.out/'scores.json',dict(config=config,best=best,history=history))
        print('epoch',j,round(fit['loss'],4),valid,round(entry['cpu'],2),entry['rss_kib'],flush=True)
        t=time.process_time()
        w=time.monotonic()
        if a.stop and len(history)>=a.stop:break
    if len(history)==a.epochs:
        artifacts={}
        for name in ('initial','best','int8'):
            path=a.out/(name+'.safetensors')
            model,info=load(path)
            check(info['meta']['config']==config,'different artifact')
            result=one(model,None,val,best[1],a,False)
            if name=='best':check(result==history[best[1]]['valid'],'changed validation')
            artifacts[name]=dict(valid=result,digest=sha(path.read_bytes()))
        write(a.out/'scores.json',dict(config=config,best=best,history=history,artifacts=artifacts,
                                           final_cpu=time.process_time()-t,final_wall=time.monotonic()-w))
        print('done',best,{k:(v['valid']['actual'],v['valid']['matches']) for k,v in artifacts.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['terms','local','uniform'],default='terms')
    p.add_argument('--loss',choices=['pretext','energy','unmodified','both','trajectory'],default='both')
    for key,value in dict(seed=461,width=32,depth=3,epochs=16,batch=16,limit=1392,stop=0).items():
        p.add_argument('--'+key,type=int,default=value)
    run(p.parse_args())
