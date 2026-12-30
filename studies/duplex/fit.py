"""Training and reproducible interrupted runs on synthetic train trajectories only."""
from neural import (Path,torch,nn,F,os,digest,require,Policy,export,load,json,describe)
import io
import argparse
import time
import resource
import sqlite3
from collections import defaultdict
import numpy as np


def sha_info(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(',',':')).encode())


def read_data(db,n,split):
    con=sqlite3.connect('file:'+str(db.resolve())+'?mode=ro',uri=True)
    base=json.loads(con.execute('select config from meta').fetchone()[0])
    rows=con.execute('select i,parent,fold,labels,blob from training where i<? order by i',(n,))
    roles=[defaultdict(list),defaultdict(list)]
    sources=[]
    for i,p,family,seal,b in rows:
        require(i==len(sources),'missing origin')
        # Internal stopping split. All origins are from training.
        val=i%8==7 if split=='interleave' else family==split
        sources.append((p,family,seal,val,digest(b)))
        if not b:continue
        with np.load(io.BytesIO(b),allow_pickle=False) as r:
            f,c,y,meta=[r[k] for k in ('f','c','y','meta')]
        require(np.isfinite(f).all() and np.isfinite(c).all() and np.isfinite(y).all(),'nonfinite')
        require(len(f)==len(c)==len(y)==meta[:,2].sum(),'incomplete')
        begin=0
        for game,slot,m in meta:
            end=begin+m
            if m>=2:
                roles[int(val)][c.shape[1]].append((f[begin:end],c[begin:end],y[begin:end]))
            begin=end
    con.close()
    require(len(sources)==n and all(roles),'empty folds')
    return roles,dict(header=base,samples=sources)


def collate(rows):
    f,c,y=[torch.from_numpy(np.concatenate(a)) for a in zip(*rows,strict=True)]
    sizes=torch.tensor([len(a[0]) for a in rows])
    group=torch.repeat_interleave(torch.arange(len(rows)),sizes)
    start=sizes.cumsum(dim=0)-sizes
    maximum=int(sizes.max())
    index=start[:,None]+torch.arange(maximum)[None,:]
    mask=index<start[:,None]+sizes[:,None]
    index=index.masked_fill(~mask,0)
    return f,c,y,group,sizes,index,mask


def batches(portion,seed,limit):
    rng=np.random.default_rng(seed)
    groups=[]
    for n in sorted(portion):
        rows=portion[n]
        chunk=[]
        length=0
        for k in rng.permutation(len(rows)):
            row=rows[k]
            if chunk and length+len(row[0])>limit:
                groups.append(chunk)
                length=0
                chunk=[]
            length+=len(row[0])
            chunk.append(row)
        if chunk:groups.append(chunk)
    for i in rng.permutation(len(groups)):yield collate(groups[i])


def observe(batch,score,train=False,shuffle=None):
    f,c,y,group,sizes,index,mask=batch
    p=score[index].masked_fill(~mask,-1.e6)
    target=y[index]
    if shuffle is not None:
        cols=torch.rand(index.shape,generator=shuffle).masked_fill(~mask,2.).argsort(dim=-1)
        target=target.gather(1,cols)
    best=target.masked_fill(~mask,float('inf')).amin(dim=-1,keepdim=True)
    delta=(target-best).masked_fill(~mask,0.)
    # A distribution over a near-optimal set avoids penalizing ties.
    soft=F.softmax((-delta/12.).masked_fill(~mask,-1.e6),dim=-1)
    ce=-(soft*F.log_softmax(p,dim=-1)).sum(dim=1)
    def center(z):return (z-(z*mask).sum(1,keepdim=True)/sizes[:,None]).masked_fill(~mask,0.)
    error=F.smooth_l1_loss(center(p),center(-delta/22.),reduction='none').sum(dim=-1)/sizes
    loss=(ce+.55*error).mean()
    with torch.no_grad():
        regret=(delta.gather(1,p.argmax(dim=1,keepdim=True))).view(-1)
        outcomes=np.array([len(regret),len(y),float(loss.detach())*len(regret),
                    float(regret.sum()),float((regret==0).sum()),float((delta.sum(1)/sizes).sum())])
    return loss,outcomes


def summary(total):
    n,actions,loss,regret,hits,uniform=map(float,total)
    return dict(steps=int(n),actions=int(actions),loss=round(loss/n,6),regret=round(regret/n,6),
                optimal=round(hits/n,6),uniform=round(uniform/n,6))


@torch.no_grad()
def evaluate(model,items):
    model.eval()
    metrics=np.zeros((4,6))
    for b in items:
        f,c,y,group,sizes,idx,mask=b
        for j,s in enumerate((model(f,c,group,sizes),-f[:,26],-f[:,21],-f[:,24])):
            metrics[j]+=observe(b,s)[1]
    return dict(zip(('network','independent','immediate','remaining'),map(summary,metrics),strict=True))


def write_json(path,payload):
    f=path.with_suffix('.tmp')
    f.write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')
    os.replace(f,path)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    t=time.process_time()
    torch.manual_seed(a.seed)
    train_args=['style','steps','width','n','epochs','lr','batch','seed','split','shuffle']
    config={k:getattr(a,k) for k in train_args}
    (train,val),book=read_data(a.database,a.n,a.split)
    here=Path(__file__)
    sig=sha_info(dict(config=config,rows=book,version=[digest(p.read_bytes())
                                for p in [here,here.with_name('neural.py')]]))
    model=Policy(a.style,a.width,a.steps)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    batches_val=list(batches(val,0,a.batch))
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/'resume.pt'
    history=[]
    record=dict(config=config,identity=sig,source=sha_info(book),**describe(model))
    print('run',record,flush=True)
    def publish(slot,epoch):
        for quant in [False,True]:
            name=slot+('.int8' if quant else '')+'.safetensors'
            path=out/name
            key=export(model,path,dict(identity=sig,epoch=epoch),quant)
            restored,meta=load(path)
            if not quant:
                require(all(torch.equal(t,restored.state_dict()[k]) for k,t in model.state_dict().items()),
                        'export mismatch')
            record[name]=key
    if not checkpoint.is_file():
        publish('initial',0)
        print('initial',evaluate(model,batches_val),flush=True)
    else:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        require(saved['identity']==sig,'incompatible checkpoint')
        model.load_state_dict(saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        record=saved['record']
        history=saved['history']
        print('restart',len(history),flush=True)
    best=min((row['valid']['regret'] for row in history),default=float('inf'))
    offset=history[-1]['cpu'] if history else 0.
    for epoch in range(len(history)+1,a.epochs+1):
        lr=a.lr*(.16+.84*np.cos(.5*np.pi*(epoch-1)/a.epochs)**2)
        for param in opt.param_groups:param['lr']=float(lr)
        model.train()
        total=np.zeros(6)
        seed=a.seed+epoch*317
        shuffle=torch.Generator().manual_seed(seed+42) if a.shuffle else None
        for b in batches(train,seed,a.batch):
            opt.zero_grad(set_to_none=True)
            f,c,y,group,sizes,index,mask=b
            pred=model(f,c,group,sizes)
            loss,metrics=observe(b,pred,True,shuffle)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=metrics
        scores=evaluate(model,batches_val)['network']
        row=dict(epoch=epoch,train=summary(total),valid=scores,cpu=round(offset+time.process_time()-t,5))
        history.append(row)
        if scores['regret']<best:
            publish('selected',epoch)
            record['selected']=epoch
            best=scores['regret']
        tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),record=record,history=history,
                         identity=sig),tmp)
        os.replace(tmp,checkpoint)
        print(epoch,'train',row['train']['regret'],'validation',scores,'cpu',row['cpu'],
              'rss',resource.getrusage(0).ru_maxrss,flush=True)
        if epoch==a.pause:return
    publish('last',a.epochs)
    for k in ('selected','selected.int8'):
        network,_=load(out/(k+'.safetensors'))
        record[k+'_metrics']=evaluate(network,batches_val)
    print('selected',record['selected'],record['selected_metrics'],flush=True)
    record['history']=history
    record['rss_kib']=resource.getrusage(0).ru_maxrss
    record['session_wall']=round(time.monotonic()-start,4)
    record['session_cpu']=round(time.process_time()-t,4)
    write_json(out/'learn.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('database','out'):p.add_argument(k,type=Path)
    p.add_argument('--style',default='cube')
    p.add_argument('--split',default='interleave')
    p.add_argument('--shuffle',action='store_true')
    for k,x in dict(steps=2,width=24,batch=512,seed=7189,epochs=18,lr=.0028,n=256,pause=0).items():
        p.add_argument('--'+k,type=type(x),default=x)
    run(p.parse_args())

