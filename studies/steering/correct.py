"""Fit the action generator to paired outcomes from a fixed earlier policy.

We use supervised preferences from measured sibling trajectories. The
model still predicts every legal move at every step. Paired accuracy is
only a diagnosis. Evaluate its actual programs in a separate experiment.
"""
from chooser import torch,F,restore,save,Path,fingerprint,file_sha
from consequence_data import load,MODES,check,sha,raw,Counter
from apprentice import store_state
from tablegen import write
import random
import argparse
import resource
import time


def code():
    return sha(fingerprint().encode()+Path(__file__).read_bytes()+
               b''.join(Path(__file__).with_name(p).read_bytes()
                  for p in ['consequence_data.py','consequence.py','intervene.py']))


def pack(net,bank):
    data={}
    with torch.no_grad():
        for n,(x,i,y,j) in bank.items():
            x,i,y,j=map(torch.from_numpy,(x,i,y,j))
            p=torch.cat([net(s,n,True)[0] for s in x.split(64)])
            data[n]=(x,i,y,j,p)
    return data


def batches(data,seed,budget):
    rng=random.Random(seed)
    blocks=[]
    for n,t in data.items():
        ids=list(range(len(t[0])))
        if seed is not None:rng.shuffle(ids)
        for lo in range(0,len(ids),budget):
            blocks.append((n,torch.LongTensor(ids[lo:lo+budget])))
    if seed is not None:rng.shuffle(blocks)
    for n,b in blocks:yield n,tuple(x.index_select(0,b) for x in data[n])


def difference(logits,i):
    p,q=logits.gather(1,i).unbind(1)
    return p-q


def objective(z,i,y,prior,penalty,scale):
    # A ties-aware soft target. The reference regularizer covers every
    # available move, including moves outside the measured comparison.
    target=torch.sigmoid(scale*y)
    pred=difference(z,i)
    loss=F.binary_cross_entropy_with_logits(pred,target,reduction='none')
    divergence=F.kl_div(z.log_softmax(1),prior.softmax(1),reduction='none').sum(1)
    return (loss*(.35+1.3*torch.abs(target-.5))+penalty*divergence).mean()


@torch.no_grad()
def report(net,data):
    net.eval()
    total=Counter()
    gain=penalty=0.
    rows=[]
    for n,(x,i,y,j,p) in batches(data,None,64):
        z=net(x,n,True)[0]
        check(torch.isfinite(z).all(),'decision')
        prob=difference(z,i)
        for ids,d,g,idx,top,ref in zip(i.tolist(),prob.tolist(),y.tolist(),j.tolist(),z.argmax(1).tolist(),
                                     p.argmax(1).tolist(),strict=True):
            a,b=ids
            truth=g[0]
            left=d>=0
            correct=truth>0 if left else truth<0
            new=top not in ids
            revival=g[1]*g[2]<0
            total.update(cases=1,vary=int(truth!=0),correct=int(correct),first=int(truth>0),
                         left=int(left),changed=int(top!=ref),outside=int(new),
                         flipped=int(revival),recovered=int(revival and correct),
                         compared=int(not new and truth!=0),
                         compared_correct=int(not new and ((top==a and truth>0) or (top==b and truth<0))))
            # A positive gap favors the actor. Count only the selected
            # alternative's change from keeping it, and cap timing penalties.
            gain+=0 if left else max(-2.,min(2.,-truth))
            penalty+=max(0,min(2.,(-truth if left else truth)))
            rows.append([idx,d,top,ref])
    total.update(mean_log_gain=gain/total['cases'],regret=penalty/total['cases'])
    return dict(total),sorted(rows)


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    begin=time.process_time()
    check(a.count>0 and a.val>0 and a.batch>0 and a.epochs>0,'recipe')
    check(a.layouts or a.mode in MODES[:5],'physical trial needed')
    net,header=restore(a.base)
    check(header['precision']=='float32','trainable policy')
    a.out.mkdir(exist_ok=True,parents=True)
    fit,train_meta,_=load(a,'train',a.count)
    test,dev_meta,outcomes=load(a,'selection',a.val)
    net.eval()
    fit=pack(net,fit)
    test=pack(net,test)
    config=dict(base=file_sha(a.base),actor=file_sha(a.actor),code=code(),
                training=train_meta,development=dev_meta,physical=bool(a.layouts),
                **{k:getattr(a,k) for k in ('epochs','rate','penalty','scale','mode','batch','seed')})
    cp=a.out/'resume.pt'
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.005)
    def path(k):return a.out/(k+'.safetensors')
    offset=wall=0.
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        check(state['config']==config,'resume recipe')
        net.load_state_dict(state['net'])
        optimizer.load_state_dict(state['optimizer'])
        book=state['report']
        offset=book['cpu']
        wall=book['wall']
    else:
        book=dict(config=config,initial=file_sha(a.base),gpu_seconds=0,records=[],peak_kib=0)
    print('paired',a.mode,train_meta['counts'],dev_meta['counts'],len(book['records']),flush=True)
    for epoch in range(len(book['records']),min(a.until or a.epochs,a.epochs)+1):
        loss=0.
        if epoch:
            net.train()
            for n,(x,i,y,j,p) in batches(fit,a.seed+epoch,a.batch):
                optimizer.zero_grad(set_to_none=True)
                z,_=net(x,n,True)
                value=objective(z,i,y[:,0],p,a.penalty,a.scale)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                loss+=len(x)*float(value.detach())
        metrics,_=report(net,test)
        metrics['loss']=loss/train_meta['counts']['count']
        book['records'].append(metrics)
        book.update(cpu=time.process_time()-begin+offset,wall=time.monotonic()-start+wall,
                    peak_kib=max(book['peak_kib'],resource.getrusage(0).ru_maxrss))
        store_state(cp,dict(config=config,net=net.state_dict(),optimizer=optimizer.state_dict(),report=book))
        if epoch%4==0 or epoch==a.epochs:
            print(epoch,metrics['correct'],metrics['recovered'],metrics['outside'],
                  round(metrics['regret'],5),round(book['cpu'],4),flush=True)
    if len(book['records'])<=a.epochs:return
    spec=dict(plan=config,epoch=a.epochs)
    book['final']=save(net,path('final'),spec)
    book['int8']=save(net,path('int8'),spec,True)
    q,_=restore(path('int8'))
    book['quantized'],traces=report(q,test)
    write(a.out/'pairs.json.gz',dict(outcomes=outcomes,predictions=traces))
    book.update(cpu=time.process_time()-begin+offset,wall=time.monotonic()-start+wall)
    write(a.out/'report.json',book)
    print('final',book['int8'],book['quantized'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('book','db','actor','base','out'):p.add_argument(field,type=Path)
    for field in ('layouts','platform'):p.add_argument('--'+field,type=Path)
    p.add_argument('--mode',choices=MODES,required=True)
    for k,v in dict(count=120,val=72,seed=359,epochs=16,batch=32,until=0,
                    penalty=.35,scale=18.,rate=.00016).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
