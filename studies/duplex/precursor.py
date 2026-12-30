"""Infer delayed rewards from the live circuit before a second edit.

Only attributes of the FIRST circuit, its edit descriptor and the
initial bank of instruction costs enter this policy. Training can
intervene on labels, structure or witness masks independently.
"""
from successor_set import (sha,time,resource,raw,json,torch,Path,np,zlib,Counter,sqlite3,unpack,
    Potential,Index,front,fee,array,Batch,require,skeleton,read,metrics,HERE,salience,
    transform,code as simulator,argparse)
from capabilities import ptr,SIZE,C,CELLS,key_for
from functools import lru_cache
from dataclasses import dataclass
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import io
import math
import os


def code():return sha(Path(__file__).read_bytes()+(HERE/'anatomy.cpp').read_bytes()+simulator().encode())


@lru_cache(1)
def analyzer():
    f=C.CDLL(str(HERE/'_anatomy.so')).anatomy
    f.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
    f.restype=C.c_int
    return f


def anatomy(block,nodes):
    n=len(block)
    require(n>=1 and block.shape==(n,SIZE) and block.dtype==np.uint8,'graph input')
    pool=np.empty((n,32),np.float32)
    extra=None
    if nodes:extra=np.empty((n,CELLS,32),np.float32)
    require(analyzer()(n,*ptr(block,pool),None if extra is None else extra.ctypes.data)==n,
            'invalid graph')
    return pool,extra


def parent(key,index):
    x=index.rules.evaluate([key])
    pooled,gates=anatomy(x.acts,True)
    return x,pooled,gates[0]


def unit(v,n):
    return np.eye(n,dtype=np.float32)[v]


def features(x,seed,scale,kind):
    source,shape,sites=seed
    m=x.meta
    meta=source.meta[0]
    n=len(x)
    root=int(source.masks[0,0])
    f=fee(m)//1024
    f0=int(fee(source.meta)[0]//1024)
    p=x.masks.astype(np.int32)
    parts=[m[:,:10],m[:,:10]-meta[:10],f,f-f0,
           unit(m[:,10],5),unit(m[:,12]+1,4),unit(m[:,13],3)]
    extra=None
    if kind!='blind':
        flags=p&scale.flag
        full=p[:,0]|scale.flag
        best=scale.price[full]
        correct=np.bitwise_count(p&root)
        parts.extend([np.bitwise_count(p),np.bitwise_count(flags),correct,
                      np.bitwise_count(p&~root),best,best-f,
                      np.bitwise_count(p[:,0]^root),
                      np.log1p(scale.gain(full,f)),
                      np.log1p(scale.gain(full,f-3)),
                      np.log1p(scale.gain(full,f-6)),
                      np.log1p(scale.gain(full,f-9)),
                      np.log1p(scale.gain(p[:,1]|scale.flag,f-3)),
                      np.log1p(scale.gain(np.full_like(f,root),f-6))])
        if kind!='small':
            parts.extend([((p[:,k,None]>>np.arange(20,dtype=np.int32))&1) for k in [0,1]])
            parts.append(((p[:,0,None]^root)>>np.arange(20,dtype=np.int32))&1)
    if kind not in ('small','masks'):
        pool,extra=anatomy(x.acts,kind=='gates')
        at=m[:,11]
        padding=np.zeros((1,32),np.float32)
        site=np.vstack((sites,padding))[at]
        parts.extend([pool,pool-shape,site])
    X=np.column_stack(parts).astype(np.float32,copy=False)
    require(np.isfinite(X).all(),'nonfinite features')
    return X,extra


def baseline(x,seed,scale):
    s=salience(x,scale)
    parent=seed[0]
    m=x.masks[:,0].astype(np.int32)
    root=int(parent.masks[0,0])
    f=fee(x.meta)//1024
    cost0=int(fee(parent.meta)[0]//1024)
    complete=(m&scale.flag)==scale.flag
    counts=np.bitwise_count(m).astype(np.float64)
    reach=scale.price[m|scale.flag]
    released=cost0-f
    retained=np.bitwise_count(m&root).astype(np.float64)
    novel=counts-retained
    # Strong explicit relaxations for the cost of a backward repair.
    # Include illegal states and compare against the strictly valid subset.
    prior=np.log1p(scale.gain(m|scale.flag,f-6))+.3*retained+1.2*complete
    quality=np.maximum(-9,reach-f)+1.7*counts+4*complete
    # A removal is cheap to undo. An added gate has to unlock a
    # larger simplification. Reward coverage at the original price.
    repair=np.log1p(scale.gain(m|scale.flag,np.minimum(f,cost0)-4))+complete*6
    repair+=.3*retained+.2*novel+.4*(x.meta[:,10]==0)
    return dict(widest=counts,cheapest=-f,valid=quality-100*(~complete),
             retained=retained+complete*3+.75*novel,prior=prior,repair=repair,
             budget=quality,greedy=scale.gain(m,f),released=released+3*counts+5*complete,
             **{f'halo{j}':v for j,v in enumerate(s.T)})


def objects(rec):
    q=rec['decisions']
    return Batch(np.stack([array(bytes.fromhex(v['key'])) for v in q]),
                 np.asarray([v['profile'] for v in q],np.uint64),
                 np.asarray([v['entry'] for v in q],np.int32))


def labels(rec):
    groups=[]
    for d in rec['decisions']:
        value=d['found'][0][0] if d['found'] else 0
        groups.append([value,d['margin'],d['valid']/max(1,d['n']),d['good'],d['n']])
    return np.asarray(groups,np.float32)


def digest(rows):
    return sha(raw([{k:v for k,v in r.items() if k!='cpu'} for r in rows]))


def sample(args,index):
    db=sqlite3.connect(args.db.resolve().as_uri()+'?mode=ro',uri=True)
    spec=json.loads(db.execute('select value from cfg where id=1').fetchone()[0])
    require(spec['code']==simulator() and spec['index']==sha(args.index.read_bytes()),'simulator mismatch')
    banks=front(index,spec['seed'])
    require(sha(raw(banks))==spec['bank'],'wrong seed order')
    all_rows=[]
    # A development-only run may split the tail of the first fitting
    # shard at contiguous family boundaries. These results remain internal.
    if args.tail:
        plan=[(0,0,args.train),(0,args.train,args.dev)]
    else:plan=[(0,0,args.train),(1,0,args.dev)]
    seen=set()
    for split,start,n in plan:
        rows=[]
        for j in range(start,start+n):
            r=read(db,split*10000+j)
            require(r and r['parent']==banks[split][j] and len(r['decisions'])==spec['draws'],
                    f'incomplete trajectories at {split} {j}')
            require(r['parent']['family'] not in seen,'overlapping seed families')
            rows.append(r)
        seen.update(r['parent']['family'] for r in rows)
        all_rows.append(rows)
    db.close()
    return spec,all_rows


def dataset(rows,index,scale,kind,audit=False):
    x=[];z=[];y=[];controls=[]
    for j,r in enumerate(rows):
        key=bytes.fromhex(r['parent']['key'])
        seed=parent(key,index)
        b=objects(r)
        if audit and j%29==0:
            full=index.rules.expand(key,31,16384)
            check=full.take([d['at'] for d in r['decisions']])
            require(all(np.array_equal(getattr(check,k),getattr(b,k))
                      for k in ('acts','meta','masks')),'invalid intermediate replay')
        fx,fz=features(b,seed,scale,kind)
        x.append(fx)
        if fz is not None:z.append(fz)
        y.append(labels(r))
        if audit:controls.append(baseline(b,seed,scale))
    values=dict(x=torch.tensor(np.stack(x)),y=torch.tensor(np.stack(y)))
    if z:values['z']=torch.tensor(np.stack(z))
    compare={k:np.stack([c[k] for c in controls]) for k in controls[0]} if controls else {}
    return values,compare


class Judge(nn.Module):
    def __init__(self,columns,width,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('shift',torch.zeros(columns))
        self.register_buffer('scale',torch.ones(columns))
        hidden=16 if kind=='gates' else 0
        self.node=None
        if hidden:
            self.node=nn.Sequential(nn.Linear(32,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        # The small variant has a deliberately compact critical path.
        self.model=nn.Sequential(nn.Linear(columns+2*hidden,width),nn.SiLU(),
                   nn.Linear(width,width),nn.SiLU(),nn.Linear(width,6))
    def fit(self,x):
        f=x.reshape(-1,x.shape[-1])
        self.shift.copy_(f.mean(0));self.scale.copy_(1/f.std(0).clamp_min(.15))
    def forward(self,x,z=None):
        v=((x-self.shift)*self.scale).clamp(-6.,6.)
        if self.node is not None:
            mask=z[...,-1:]
            h=self.node(z)*mask
            v=torch.cat((v,h.amax(-2),h.sum(-2)/mask.sum(-2).clamp_min(1)),dim=-1)
        return self.model(v)


def priority(y):
    # One ranking score trained by both discrimination and relative utility.
    return y[...,0]+.35*y[...,1]+.5*y[...,2]


def criterion(p,q):
    gain=q[...,0]
    positive=(gain>0).float()
    # Only a small fraction of first moves have any delayed reward.
    log=torch.log1p(gain)
    eligible=positive.sum(1)>0
    prob=(log+.25*positive)
    prob=prob/prob.sum(1,keepdim=True).clamp_min(1.)
    def soft(target,pred,up):
        return ((1+(up-1)*target)*F.binary_cross_entropy_with_logits(pred,target,reduction='none')).mean()
    relative=-(prob*F.log_softmax(priority(p),dim=1)).sum(1)
    rank=(relative*eligible).sum()/eligible.sum().clamp_min(1)
    return (rank+soft(positive,p[...,0],8)+.5*soft((gain>15).float(),p[...,1],20)+
            .2*F.smooth_l1_loss(p[...,2],log)+.1*F.smooth_l1_loss(p[...,3],q[...,1])+
            F.mse_loss(p[...,4].sigmoid(),q[...,2])+.15*F.smooth_l1_loss(p[...,5],torch.log1p(q[...,3])))


def quality(scores,targets,budgets=(1,3,8,16)):
    y=targets[...,0]
    oracle=y.max(1)
    val=np.take_along_axis(y,np.argsort(-scores,axis=1,kind='stable'),axis=1)
    best=np.maximum.accumulate(val,axis=1)
    cost=np.take_along_axis(targets[...,4],np.argsort(-scores,axis=1,kind='stable'),axis=1)
    stats=[]
    for t in budgets:
        v=best[:,min(t,best.shape[1])-1]
        ratio=np.log1p(v)/np.log1p(oracle).clip(min=1.e-7)
        stats.append(dict(k=t,hit=int((v>0).sum()),perfect=int(((v==oracle)&(v>0)).sum()),
                     capture=round(float(ratio.mean()),7),saved=int(v.sum()),edits=int(cost[:,:t].sum())))
    return stats


def predict(net,data):
    with torch.inference_mode():
        return priority(net(data['x'],data.get('z'))).numpy()


def fit(X,Y,kind,seed,config,out,settings):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    d=X['x'].shape[-1]
    width=settings.width if kind!='small' else min(settings.width,32)
    model=Judge(d,width,kind)
    model.fit(X['x'])
    opt=torch.optim.AdamW(model.parameters(),lr=settings.lr,weight_decay=.03)
    y=X['y']
    if kind=='shuffled':
        permutation=torch.as_tensor(np.stack([rng.permutation(y.size(1)) for u in y]))
        y=y[torch.arange(len(y))[:,None],permutation]
    top=-1
    saved=[]
    t=time.process_time()
    start=quality(predict(model,Y),Y['y'].numpy())
    base=dict(seed=seed,kind=kind,width=width,columns=d,config=config)
    for step in range(1,settings.epochs+1):
        order=rng.permutation(y.size(0))
        total=0.
        for j in range(0,len(order),settings.batch):
            idx=torch.tensor(order[j:j+settings.batch])
            opt.zero_grad(set_to_none=True)
            z=X['z'][idx] if 'z'in X else None
            p=model(X['x'][idx],z)
            loss=criterion(p,y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(idx)
        result=quality(predict(model,Y),Y['y'].numpy())
        saved.append(dict(epoch=step,loss=total/len(order),dev=result))
        rating=sum(r['capture'] for r in result[:3])
        if rating>top:
            top=rating
            best=step
            tmp=out.with_suffix('.working')
            save_file(model.state_dict(),tmp,metadata={'policy':raw(dict(base,step=step)).decode()})
            tmp.replace(out)
        if step==1 or step%12==0:
            print(kind,seed,step,round(total/len(order),4),
                  [(r['k'],r['hit'],round(r['capture'],4),r['saved']) for r in result[:3]],
                  round(time.process_time()-t,3),flush=True)
    return dict(base,params=sum(p.numel() for p in model.parameters()),selected=best,
          hash=sha(out.read_bytes()),initial=start,epochs=saved,seconds=round(time.process_time()-t,6))


def restore(path):
    from safetensors import safe_open
    with safe_open(path,framework='pt',device='cpu') as archive:
        spec=json.loads(archive.metadata()['policy'])
    require(spec['config']['engine']==code(),'policy build')
    model=Judge(spec['columns'],spec['width'],spec['kind'])
    model.load_state_dict(load_file(path))
    model.eval()
    return model,spec


def objective(sets):
    q=sets['y'].numpy()
    return dict(parents=len(q),solvable=int(np.sum(q[...,0].max(1)>0)),
              best=int(q[...,0].max(1).sum()),changes=int((q[...,0]>0).sum()))


def overlap(rows):
    def keys(g):
        return {d['key'] for r in g for d in r['decisions']}
    a,b=map(keys,rows)
    return dict(train=len(a),dev=len(b),intermediate_duplicates=len(a&b),
                repeat_mass=sum(int(d['key'] in a) for r in rows[1] for d in r['decisions']))


def run(args):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    t=time.process_time()
    index,source=Index.restore(args.index)
    scale=Potential.make(index)
    spec,rows=sample(args,index)
    require(args.train>0 and args.dev>0 and args.epochs>0 and args.batch>0 and args.lr>0,'fit')
    require(len(args.seeds)==len(set(args.seeds)) and len(args.kinds)==len(set(args.kinds)),'settings')
    config=dict(sampling=spec,engine=code(),hashes=[digest(v) for v in rows],settings=
         {k:v for k,v in vars(args).items() if not isinstance(v,Path)})
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    stamp=out/'run.json'
    if stamp.exists():require(json.loads(stamp.read_bytes())==config,'resume mismatch')
    else:stamp.write_bytes(raw(config)+b'\n')
    ov=overlap(rows)
    print('start',config['engine'],config['hashes'],ov,round(time.process_time()-t,3),flush=True)
    book={}
    for kind in args.kinds:
        X,_=dataset(rows[0],index,scale,kind)
        Y,controls=dataset(rows[1],index,scale,kind,True)
        if not book:
            rng=np.random.default_rng(9911)
            controls['uniform']=rng.random(Y['y'].shape[:2])
            controls['oracle']=Y['y'].numpy()[...,0]
            book.update(train=objective(X),dev=objective(Y),overlap=ov,
                       baselines={k:quality(v,Y['y'].numpy()) for k,v in controls.items()},arms={})
            print('goals',book['train'],book['dev'],flush=True)
            for k,v in book['baselines'].items():
                print('control',k,[(r['hit'],round(r['capture'],4),r['saved']) for r in v[:3]],flush=True)
        for seed in args.seeds:
            tag=kind+str(seed)
            name=out/(tag+'.safetensors')
            info=out/(tag+'.json')
            if info.exists():
                report=json.loads(info.read_bytes())
                require(report['config']==config and report['hash']==sha(name.read_bytes()),'weights changed')
            else:
                report=fit(X,Y,kind,seed,config,name,args)
            model,cfg=restore(name)
            chosen=report['epochs'][report['selected']-1]['dev']
            require(cfg['config']==config and cfg['step']==report['selected']
                    and quality(predict(model,Y),Y['y'].numpy())==chosen,'replay')
            if not info.exists():
                tmp=info.with_suffix('.writing')
                tmp.write_bytes(raw(report)+b'\n')
                tmp.replace(info)
            book['arms'][tag]=dict(steps=report['selected'],chosen=chosen,final=report['epochs'][-1]['dev'])
            print('saved',tag,report['selected'],report['hash'][:12],
                 [(r['hit'],round(r['capture'],4),r['saved']) for r in chosen[:3]],flush=True)
        del X,Y
    book.update(config=config,peak_kib=resource.getrusage(0).ru_maxrss,current_cpu=time.process_time()-t)
    (out/'scores.json').write_bytes(raw(book)+b'\n')
    print('done',len(book['arms']),round(book['current_cpu'],4),book['peak_kib'],flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('index','db','out'):p.add_argument(k,type=Path)
    for k,v in dict(train=512,dev=96,epochs=24,batch=16,width=72,lr=.003).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--tail',action='store_true')
    modes=['small','masks','joint','blind','shuffled','gates']
    p.add_argument('--kinds',nargs='+',choices=modes,default=modes)
    p.add_argument('--seeds',nargs='+',type=int,default=[991,2539,8473])
    return p


if __name__=='__main__':run(parser().parse_args())
