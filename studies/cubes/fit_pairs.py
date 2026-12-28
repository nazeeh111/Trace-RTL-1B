"""Train a predicate generator with exact counterfactual supervision."""
from correlate import (Inputs,Policy,export,restore,cat,shifted,add,long,torch,F,nn,raw,Path,Counter,
           time,sha,require,np,math,softmax,code as model,direct,generate,layers)
from projection import (load,reconstruct,unpack,open_db,header,code as features,json,resource,argparse)
from train import write
import random


def code():return sha(Path(__file__).read_bytes()+model().encode())


def dataset(a):
    book=load(a.book)
    d=open_db(a.features)
    cfg=header(d)
    require(cfg['manifest']==sha(raw(book)) and cfg['version']==features(),'features')
    data=[]
    seal=[]
    for part,end in [('train',a.train),('selection',a.valid)]:
        rows=[]
        for i,row in enumerate(book['parts'][part][:end]):
            key=(part,i,row['digest'])
            s=d.execute('select data from cases where part=? and idx=? and key=?',key).fetchone()
            require(s,'missing feature row '+part+' '+str(i))
            x=unpack(s[0])
            x['parent']=row
            x['seed']=int(row['digest'][:15],16)
            rows.append(x)
            seal.append([*key,sha(s[0])])
        require(len(rows)==end,'short split')
        data.append(rows)
    return *data,sha(raw([cfg,seal])),cfg['teacher']['effort']


def batches(rows,a,epoch,fit):
    order=list(rows)
    if fit:random.Random(1051*a.seed+epoch).shuffle(order)
    buf=[]
    count=0
    for item in order:
        size=len(item['wire'])+len(item['src'])
        if buf and (len(buf)==a.batch or size+count>a.edges):
            yield buf
            buf=[]
            count=0
        buf.append(item)
        count+=size
    if buf:yield buf


class Labels:
    def __init__(self,d,rows,mode,temperature):
        self.k=shifted(rows,'member','tests')
        self.g=shifted(rows,'plan','block')
        self.group=shifted(rows,'block','state')
        self.p=d.p
        self.n=len(self.group)
        self.active=torch.bincount(self.group,minlength=d.p)>0
        self.count=int(self.active.sum())
        values=cat(rows,'regrets')
        self.truth=values[:,0]
        if mode=='shuffled':
            costs=self.truth.clone()
            off=0
            for r in rows:
                rng=np.random.default_rng(r['seed'])
                for i in np.unique(r['block']):
                    ids=np.flatnonzero(r['block']==i)+off
                    costs[ids]=self.truth[rng.permutation(ids)]
                off+=len(r['block'])
        elif mode=='greedy':costs=values[:,1]
        elif mode=='prefix':costs=values[:,2]
        elif mode=='imitation':costs=(values[:,0]>0.).float()*100.
        else:costs=self.truth
        self.probs=softmax(-costs/temperature,self.group,self.p)
        self.inclusion=add(self.probs[self.g],self.k,d.w).clamp(0.,1.)
        self.keep=d.b[:,0]>.26
        self.norm=self.inclusion.sum().clamp_min(1.)

    def read(self,z):
        score=add(z[self.k],self.g,self.n)
        prob=softmax(score,self.group,self.p)
        rank=-(self.probs*torch.log(prob.clamp_min(1.e-15))).sum()/self.count
        ce=F.binary_cross_entropy_with_logits(z,self.inclusion,reduction='none')
        return rank+.45*(ce*self.keep).sum()/self.norm,score

    def check(self,score):
        high=score.new_full((self.p,),-torch.inf).scatter_reduce_(0,self.group,score,'amax')
        ids=torch.arange(self.n)
        pick=torch.where(score==high[self.group],ids,self.n)
        where=ids.new_full((self.p,),self.n).scatter_reduce_(0,self.group,pick,'amin')
        cost=self.truth[where[self.active]]
        return dict(sites=self.count,hits=int((cost==0.).sum()),regret=int(cost.sum()))


def epoch(net,opt,rows,a,i):
    training=opt is not None
    net.train(training)
    report=Counter()
    for batch in batches(rows,a,i,training):
        d=Inputs(batch)
        t=Labels(d,batch,a.lesson if training else 'future',a.temperature)
        with torch.set_grad_enabled(training):
            z=net(d)
            loss,scores=t.read(z)
            require(torch.isfinite(loss),'invalid model')
            if training:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
                opt.step()
        report.update(n=len(batch),loss=float(loss.detach())*len(batch),nodes=d.n,signals=d.w,
                      edges=len(d.source),**t.check(scores.detach()))
    return dict(report,objective=report['loss']/report['n'],accuracy=report['hits']/report['sites'])


def attempt(net,rows,effort):
    out=Counter()
    for row in rows:
        c=reconstruct(row['parent'])
        g,r=direct(c,net,effort)
        m=r['result']
        words=set(map(tuple,row['words'].tolist()))
        missing=sum(v not in words for cand in r['program'] for v in cand)
        out.update(n=1,cost=m['units'],aig=m['aig'],free=m['free'],new=missing,queries=r['queries'])
    return dict(out)


def show(r):return [round(r[k],4) for k in ('objective','accuracy','regret','signals')]


def fit(a):
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    tic=time.process_time()
    start=time.monotonic()
    train,val,identity,effort=dataset(a)
    net=Policy(a.width,a.layers,a.view)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,foreach=False,weight_decay=.01)
    cfg={k:v for k,v in vars(a).items() if k not in ('book','features','out','stop')}
    cfg.update(cohort=identity,parameters=sum(x.numel() for x in net.parameters()),version=code(),effort=effort)
    key=sha(raw(cfg))
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    results=out/'scores.json'
    path=out/'recover.pt'
    logs=[]
    print('train',key,cfg['parameters'],a.train,a.lesson,a.view,flush=True)
    if path.exists():
        info=torch.load(path,map_location='cpu',weights_only=True)
        require(info['key']==key,'training setup changed')
        net.load_state_dict(info['network'])
        opt.load_state_dict(info['optimizer'])
        logs=info['logs']
    else:export(net,out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for i in range(len(logs),a.epochs):
        for g in opt.param_groups:g['lr']=a.lr*(.12+.88*math.cos(.5*math.pi*i/a.epochs)**2)
        first=epoch(net,opt,train,a,i)
        second=epoch(net,None,val,a,i)
        logs.append(dict(train=first,validation=second,cpu=time.process_time()-tic,
                         wall=time.monotonic()-start,peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0))
        part=path.with_suffix('.part')
        torch.save(dict(key=key,network=net.state_dict(),optimizer=opt.state_dict(),logs=logs),part)
        part.replace(path)
        write(results,dict(cfg=cfg,logs=logs))
        print('epoch',i,show(first),show(second),round(logs[-1]['cpu'],3),logs[-1]['peak_kib'],flush=True)
        if a.stop and i+1==a.stop:return
        tic=time.process_time()
        start=time.monotonic()
    for label in ('last','int8'):export(net,out/(label+'.safetensors'),dict(cfg=cfg,epoch=a.epochs-1),label=='int8')
    items={}
    for label in ('last','int8','initial'):
        file=out/(label+'.safetensors')
        m,info=restore(file)
        require(info['meta']['cfg']==cfg,'network identity')
        result=epoch(m,None,val,a,a.epochs-1)
        if label=='last':require(result==logs[-1]['validation'],'replay mismatch')
        generated=attempt(m,val[:a.test],effort)
        items[label]=dict(result=result,sha256=sha(file.read_bytes()),generation=generated)
        print(label,show(result),generated,flush=True)
    write(results,dict(cfg=cfg,logs=logs,checkpoints=items,audit_cpu=time.process_time()-tic,
                 audit_wall=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','features','out'):p.add_argument(k,type=Path)
    p.add_argument('--view',choices=['local','both','incoming','outgoing','pairs'],default='both')
    p.add_argument('--lesson',choices=['future','prefix','greedy','imitation','shuffled'],default='future')
    p.add_argument('--temperature',type=float,default=3.)
    p.add_argument('--lr',type=float,default=.003)
    for k,v in dict(seed=611,train=2097,valid=190,epochs=18,width=40,layers=2,batch=24,edges=48000,
                     test=48,stop=0).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(1<=a.epochs<=100 and a.edges>0 and a.batch>0 and 0<a.temperature<100 and 0<a.lr<1
            and 8<=a.train<=2097 and 8<=a.valid<=190,'settings')
    fit(a)
