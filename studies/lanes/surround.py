"""Predict the best complete solution containing a proposed wire."""
from context_value import (code as corpus,DIM,LOCAL,view,indices,describe,load,database,
                           unpack,bits,require,raw,sha,Path,json,np,resource,argparse,time)
from fit_spin import (Network,energy,epoch,report,write,torch,math,random,code as trainer)
from spin import (nn,read,store,quantized,dynamic,replace)


def code():return sha(Path(__file__).read_bytes()+(corpus()+trainer()).encode())


class Model(Network):
    def __init__(self,h=48,depth=2,latent=4,mode='triples',direction='both'):
        super().__init__(h,depth,latent,mode)
        self.nodes[0]=nn.Linear(DIM,h)
        self.config.update(direction=direction)
        self.direction=direction

    def forward(self,d):
        if self.direction!='both':
            d=d.clone()
            if self.direction=='inner':d[:,:, :,LOCAL:]=0.
            elif self.direction=='outer':d[:,:,:,0:48]=0.
            else:raise ValueError('unknown edge context')
        return super().forward(d)


def publish(net,path,meta,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='full-tree-prices',version=code(),config=net.config,
                                 precision='int8' if q8 else 'float32',meta=meta))


def restore(path):
    h,w=read(path)
    require(h['kind']=='full-tree-prices' and h['version']==code(),'wrong whole-tree model')
    net=Model(**h['config'])
    ops={}
    if h['precision']=='int8':
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                ops[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(h['precision']=='float32','unknown format')
    net.load_state_dict(w)
    for k,op in ops.items():replace(net,k,op)
    return net.eval(),h


@torch.no_grad()
def fields(net,c):
    batches={}
    for u in c.splits:
        if u==c.root:continue
        ids=indices(c.active[u])
        x=view(c,u,ids,describe(c,u,ids))
        batches.setdefault(len(ids),[]).append((u,x))
    result={}
    for task in batches.values():
        mu,z=net(torch.from_numpy(np.stack([v for _,v in task])))
        for (u,_),val,field in zip(task,mu.tolist(),z.numpy(),strict=True):
            result[u]=(val,field)
    return result


def section(db,book,part,size,lesson):
    buckets={}
    checks=[]
    for i,r in enumerate(book['parts'][part][:size]):
        hit=db.execute('select parent,item from attempts where fold=? and idx=?',(part,i)).fetchone()
        require(hit and hit[0]==r['digest'],'incomplete features')
        checks.append(sha(hit[1]))
        for u,x,t,v in unpack(hit[1]):
            desired=v if part=='train' and lesson=='inside' else t
            buckets.setdefault(len(x),[]).append((x,desired))
    data={}
    for n,group in sorted(buckets.items()):
        x,t=zip(*group)
        data[n]=(torch.tensor(np.stack(x),dtype=torch.float32),
                 torch.tensor(np.stack(t),dtype=torch.float32),torch.from_numpy(bits(n)))
    return data,sha(raw(checks))


def train(a):
    tick=time.process_time()
    t0=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    db=database(book,a.features)
    data,key=section(db,book,'train',a.train,a.lesson)
    valid,key2=section(db,book,'selection',a.valid,a.lesson)
    if a.lesson=='shuffled':
        r=random.Random(a.seed+786)
        for n,(x,y,s) in data.items():
            idx=list(range(len(y)))
            r.shuffle(idx)
            data[n]=(x,y[idx],s)
    net=Model(a.width,a.depth,a.latent,a.mode,a.direction)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('book','features','out','stop')}
    cfg.update(engine=code(),manifest=sha(raw(book)),train_hash=key,validation_hash=key2,
               parameters=sum(p.numel() for p in net.parameters()))
    sig=sha(raw(cfg))
    print('training',sig,cfg['parameters'],a.train,a.lesson,a.latent,flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    state=a.out/'state.pt'
    scores=a.out/'scores.json'
    rows=[]
    if state.exists():
        z=torch.load(state,map_location='cpu',weights_only=True)
        require(z['cfg']==cfg,'changed protocol')
        net.load_state_dict(z['weights'])
        opt.load_state_dict(z['optimizer'])
        rows=z['records']
    else:publish(net,a.out/'initial.safetensors',dict(cfg=cfg,epoch=-1))
    for j in range(len(rows),a.epochs):
        rate=a.lr*(.15+.85*(.5+.5*math.cos(math.pi*j/a.epochs)))
        for g in opt.param_groups:g['lr']=rate
        train_stats=epoch(net,opt,data,a,j)
        summary=epoch(net,None,valid,a,j)
        rec=dict(epoch=j,lr=rate,train=train_stats,valid=summary,cpu=time.process_time()-tick,
                 wall=time.monotonic()-t0,peak_kib=resource.getrusage(0).ru_maxrss)
        rows.append(rec)
        torch.save(dict(cfg=cfg,weights=net.state_dict(),optimizer=opt.state_dict(),records=rows),
                   a.out/'state.partial')
        (a.out/'state.partial').replace(state)
        write(scores,dict(cfg=cfg,logs=rows))
        print(j,round(train_stats['loss'],4),report(summary),round(rec['cpu'],3),rec['peak_kib'],flush=True)
        tick=time.process_time();t0=time.monotonic()
        if a.stop==j+1:break
    if len(rows)==a.epochs:
        for k in ('last','int8'):
            publish(net,a.out/(k+'.safetensors'),dict(cfg=cfg,epoch=a.epochs-1),k=='int8')
        checks={}
        for k in ('initial','last','int8'):
            path=a.out/(k+'.safetensors')
            actor,header=restore(path)
            require(header['meta']['cfg']==cfg,'version mismatch')
            result=epoch(actor,None,valid,a,a.epochs-1)
            if k=='last':require(result==rows[-1]['valid'],'replay mismatch')
            checks[k]=dict(sha=sha(path.read_bytes()),results=result)
        write(scores,dict(cfg=cfg,logs=rows,checkpoints=checks,audit_cpu=time.process_time()-tick,
                          audit_wall=time.monotonic()-t0))
        print('checks',{k:report(v['results']) for k,v in checks.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','features','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['triples','pairs'],default='triples')
    p.add_argument('--direction',choices=['both','inner','outer'],default='both')
    p.add_argument('--lesson',choices=['price','imitate','shuffled','inside'],default='price')
    p.add_argument('--lr',type=float,default=.002)
    for k,v in dict(seed=431,epochs=20,train=6144,valid=288,width=48,depth=2,latent=4,
                    batch=96,edges=3800,stop=0).items():p.add_argument('--'+k,type=int,default=v)
    train(p.parse_args())
