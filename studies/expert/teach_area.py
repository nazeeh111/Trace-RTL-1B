"""Train relative area models on exactly verified cone implementations.

Labels include every returned timing value. Both the current teacher
and the auxiliary lane corpus must close the isolated 2 ns contract.
The experiment deliberately stops instead of filtering out late graphs.
"""
from coupling import Model,save,restore,code as model_code,batch,torch,F
from cones import (load,unit,Task,sha,time,check,Path,Counter,np,json)
from package import sha as file_sha
import itertools
import random
import math
import argparse
import resource
import gzip


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('cones.py').read_bytes()+model_code().encode())


def targets(t):
    check(all(s>=0 and math.isfinite(s) and h for a,s,h in t.metrics),'unverified or late')
    return [[unit(a),100*(2.-s)] for a,s,h in t.metrics]


def stream(tasks,size,epoch=None,shuffle=False):
    ids=list(range(len(tasks)))
    if epoch is not None:random.Random(epoch).shuffle(ids)
    for k in range(0,len(ids),size):
        rows=[tasks[j] for j in ids[k:k+size]]
        examples=[]
        pairs=[]
        y=[]
        for row in rows:
            tag=targets(row)
            if shuffle:
                random.Random('label permutation/'+row.tag).shuffle(tag)
            start=len(y)
            y.extend(tag)
            examples.extend(row.versions)
            pairs.extend(itertools.combinations(range(start,len(y)),2))
        a=torch.tensor(pairs,dtype=torch.long).view(-1,2).T
        yield rows,batch(examples),torch.tensor(y,dtype=torch.float32),a


def loss(pred,y,pairs,*,relative):
    individual=F.smooth_l1_loss((pred-y)/4.,torch.zeros_like(y),reduction='none').mean(0)
    value=individual[0]+.15*individual[1]
    if not relative or pairs.shape[1]==0:return value
    i,j=pairs
    gap=(pred[i]-pred[j])
    true=y[i]-y[j]
    changed=true[:,0].ne(0)
    discrepancy=F.smooth_l1_loss(gap,true,reduction='none')
    # Encourage equal predictions for indifferent choices. Avoid a
    # constant prediction by balancing clear and tied comparisons.
    costs=discrepancy[:,0]+.08*discrepancy[:,1]
    rank=F.softplus(-gap[:,0]*true[:,0].sign())
    def weighted(q,mask):return (q*mask).sum()/mask.sum().clamp_min(1)
    return .3*value+weighted(costs+.5*rank,changed)+.5*weighted(costs,~changed)


@torch.inference_mode()
def evaluate(net,data,keep=False):
    net.eval()
    score=Counter()
    records=[]
    t=time.process_time()
    for rows,x,y,ij in stream(data,128):
        out=net(*x)
        check(torch.isfinite(out).all(),'non-finite score')
        i,j=ij
        d=y[i,0]-y[j,0]
        z=out[i,0]-out[j,0]
        mask=d!=0
        score.update(vertices=len(x[0]),graphs=len(y),tasks=len(rows),pairs=len(d),variable=int(mask.sum()),
                     right=int((z*d>0).sum()),equal=int(((z==0)&mask).sum()),
                     signed_error=float((z-d).abs().sum()),
                     area_error=float((y[:,0]-out[:,0]).abs().sum()),
                     delay_error=float((y[:,1]-out[:,1]).abs().sum()))
        offset=0
        for task in rows:
            n=len(task.versions)
            q=out[offset:offset+n,0].tolist()
            prices=[unit(s[0]) for s in task.metrics]
            best=min(range(1,n),key=q.__getitem__) if n>1 else 0
            score.update(original=prices[0],win=int(prices[best]<prices[0]),
                worse=int(prices[best]>prices[0]),saved=max(0,prices[0]-prices[best]),
                possible=prices[0]-min(prices),raw=prices[0]-prices[best])
            if keep:records.append((task.tag,task.parent,task.programs,task.metrics,q))
            offset+=n
        check(offset==len(y),'scoring coverage')
    return dict(score),records,time.process_time()-t


def rank(q):
    # Optimize ranking, never the retained savings printed by evaluation.
    return (q['right']+.5*q['equal'],-q['signed_error'],-q['area_error'])


def save_checkpoint(file,values):
    tmp=file.with_suffix('.part')
    torch.save(values,tmp)
    tmp.replace(file)


def run(a):
    t=time.process_time()
    w=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    check(a.epochs>0 and a.seed>=0 and 1<=a.batch<=1024 and 0<a.lr<=.1 and
          a.until>=0 and a.limit>=0 and a.dev>=0,'configuration')
    check(a.domain!='lanes' or (a.feedback=='absolute' and not a.base),'independent pretraining')
    train,dev,description=load(a.database,a.domain,a.limit,a.dev)
    print('records',description,round(time.process_time()-t,3))
    check(train and dev,'no examples')
    visible={k:v for k,v in vars(a).items() if k not in ('database','out','until','base')}
    net=Model(a.width,a.rounds,a.mode)
    if a.base:
        encoder,info=restore(a.base)
        cfg=info['meta']['spec']
        check(cfg['recipe']['domain']=='lanes' and cfg['version']==code() and info['precision']=='float32' and
              (encoder.width,encoder.rounds,encoder.mode)==(net.width,net.rounds,net.mode),'pretraining scheme')
        net.load_state_dict(encoder.state_dict())
    spec=dict(version=code(),recipe=visible,torch=str(torch.__version__),data=description,
           base=file_sha(a.base) if a.base else None,parameters=sum(v.numel() for v in net.parameters()))
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01)
    step=out/'resume.pt'
    if step.exists():
        saved=torch.load(step,map_location='cpu',weights_only=True)
        check(saved['spec']==spec,'trial changed')
        opt.load_state_dict(saved['opt'])
        net.load_state_dict(saved['net'])
        book=saved['book']
        print('resuming',book['updates'])
    else:
        initial,_,eval_cpu=evaluate(net,dev)
        save(net,out/'initial.safetensors',dict(spec=spec,epoch=0))
        book=dict(history=[],best=None,updates=0,cpu=0.,wall=0.,peak_kib=0,gpu_seconds=0,
                  initial=initial,initial_eval_cpu=eval_cpu)
    cpu0=book['cpu'];wall0=book['wall']
    def tick():
        book.update(cpu=cpu0+time.process_time()-t,wall=wall0+time.monotonic()-w,
                    peak_kib=max(book['peak_kib'],resource.getrusage(0).ru_maxrss))
    for epoch in range(len(book['history']),a.epochs):
        net.train()
        tally=Counter()
        for rows,x,y,ij in stream(train,a.batch,a.seed+epoch,a.feedback=='shuffle'):
            rate=(epoch+tally['tasks']/len(train))/a.epochs
            for g in opt.param_groups:
                g['lr']=a.lr*(.1+.9*math.cos(math.pi*rate/2)**2)*min(1.,(book['updates']+1)/20)
            opt.zero_grad(set_to_none=True)
            predicted=net(*x)
            cost=loss(predicted,y,ij,relative=a.feedback!='absolute')
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            book['updates']+=1
            tally.update(steps=1,tasks=len(rows),pairs=ij.shape[1],graphs=len(y),
                         vertices=len(x[0]),loss=float(cost.detach()))
        check(tally['tasks']==len(train),'lost data')
        val,_,eval_cpu=evaluate(net,dev)
        if book['best'] is None or rank(val)>book['best'][0]:
            book['best']=(rank(val),epoch+1)
            save(net,out/'best.safetensors',dict(spec=spec,epoch=epoch+1))
        book['history'].append(dict(epoch=epoch+1,train=dict(tally),dev=val,eval_cpu=eval_cpu))
        tick()
        save_checkpoint(step,dict(spec=spec,book=book,opt=opt.state_dict(),net=net.state_dict()))
        print('epoch',epoch+1,val['right'],val['variable'],val['saved'],val['possible'],
            round(val['area_error']/val['graphs'],3),round(book['cpu'],3),book['peak_kib'])
        if a.until==epoch+1:return
    save(net,out/'final.safetensors',dict(spec=spec,epoch=a.epochs))
    best,info=restore(out/'best.safetensors')
    score,preds,elapsed=evaluate(best,dev,True)
    check(score==book['history'][book['best'][1]-1]['dev'],'replay')
    save(best,out/'int8.safetensors',info['meta'],True)
    other,_=restore(out/'int8.safetensors')
    q,_,elapsed_q=evaluate(other,dev)
    payload=gzip.compress(json.dumps(preds,allow_nan=False,separators=(',',':')).encode(),mtime=0)
    (out/'predictions.json.gz').write_bytes(payload)
    book.update(weights={f.stem:file_sha(f) for f in sorted(out.glob('*.safetensors'))},
                predictions=sha(payload),quantized=q,repeat_cpu=elapsed,quantized_cpu=elapsed_q)
    tick()
    tmp=out/'report.tmp'
    tmp.write_text(json.dumps(dict(spec=spec,**book),allow_nan=False,sort_keys=True)+'\n')
    tmp.replace(out/'report.json')
    print('best',book['best'],q['right'],q['saved'],round(book['cpu'],3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('database','out'):p.add_argument(field,type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--domain',choices=['lanes','cones'],default='cones')
    p.add_argument('--feedback',choices=['absolute','relative','shuffle'],default='relative')
    p.add_argument('--mode',choices=['full','local','structure','none'],default='full')
    for k,v in dict(limit=0,dev=0,width=32,rounds=2,batch=96,epochs=16,seed=530,lr=.003,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
