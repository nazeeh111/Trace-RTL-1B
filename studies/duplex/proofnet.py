"""Learn the next logic instruction from the original goal and its exact residual.

The semantic mask, when enabled at inference, is identical across trained,
untrained and analytic controls. During training the objective is measured
over the complete vocabulary, before that inference-time filter.
"""
from obligations import (Path,np,sha,raw,json,require,torch,resource,Counter,argparse,code as interpreter,
        time,fee,defaultdict,dataclass,math,lru_cache,sqlite3,Library,Space,truth_set,masks,
        unpack_masks,header,OPS,ARITY,FEE,Macro,parse,kernel,product,ones,random,FULL,CAP,MAX,
        PINS,BEGIN,STOP,LENGTH,WIDTH,TAGS,encode,decode,packet,score,struct,io,zlib)
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file
from safetensors import safe_open
import os


def code():return sha(Path(__file__).read_bytes()+interpreter().encode())


class Formula(nn.Module):
    def __init__(self,width=96,depth=2,view='residual'):
        super().__init__()
        require(16<=width<=384 and 1<=depth<=5 and view in
            ('blind','root','residual','swapped','local'),'architecture')
        self.recipe=dict(width=width,depth=depth,view=view)
        self.token=nn.Embedding(len(TAGS),width)
        self.ancestor=nn.Embedding(len(TAGS),width//4)
        self.coord=nn.Sequential(nn.Linear(7+width//4,width),nn.SiLU(),nn.Linear(width,width))
        self.clause=nn.Linear(256,width)
        self.length=nn.Linear(1,width,bias=False)
        self.intent=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,width))
        self.wanted=nn.Sequential(nn.Linear(256,width),nn.SiLU(),nn.Linear(width,width))
        self.memory=nn.LSTM(width,width,depth,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,STOP))
        self.certificate=nn.Linear(width,256)
        self.value=nn.Linear(width,1)
        # Fixed tables must survive dequantization unchanged.
        self.register_buffer('powers',torch.arange(8,dtype=torch.uint8))
        self.register_buffer('units',torch.tensor([.5,.125,.08,.2,.1,.125,.125]))

    def read(self,queries):
        bits=((queries.unsqueeze(-1)>>self.powers)&1).flatten(2).float()
        count=bits.sum(-1,keepdim=True)
        use=count>0
        h=F.silu(self.clause(bits*count.clamp_min(1).rsqrt()*6.)+self.length(count.log1p()))
        h=h.masked_fill(~use,0.)
        mass=h.sum(1)/use.float().sum(1).clamp_min(1.)
        z=self.intent(torch.cat((mass,h.amax(1)),-1))
        if self.recipe['view'] in ('blind','local'):z=z*0.
        return z

    def forward(self,start,previous,ctx,condition,carry=None):
        view=self.recipe['view']
        if view=='swapped':condition=condition.roll(1,0)
        h=self.wanted(condition.float()/14.)
        if view in ('root','blind'):h=h*0.
        meta=self.coord(torch.cat((self.ancestor(ctx[:,:,0].long()),ctx[:,:,1:].float()*self.units),-1))
        x=self.token(previous)+meta+start[:,None,:]+h
        history,tail=self.memory(x,carry)
        return self.head(history),history,tail


def count(net):return sum(p.numel() for p in net.parameters())


def save(net,path,info,quant):
    data={}
    for k,q in net.state_dict().items():
        if q.ndim==2 and quant:
            scale=q.abs().amax(dim=1,keepdim=True).clamp_min(1.e-9)/127.
            data[k+'.unit']=scale
            q=(q/scale).round().clamp(-127,127).to(torch.int8)
        data[k]=q
    meta=dict(architecture=net.recipe,source=code(),info=info,parameters=count(net),
              precision='int8' if quant else 'fp32',tokens=TAGS)
    part=path.with_suffix('.tmp')
    save_file(data,str(part),metadata={'trace':raw(meta).decode()})
    os.replace(part,path)
    return sha(path.read_bytes())


def restore(file):
    with safe_open(str(file),framework='pt',device='cpu') as f:
        meta=json.loads(f.metadata()['trace'])
        require(meta['source']==code() and meta['tokens']==list(TAGS) and
                meta['precision'] in ('int8','fp32'),'formula version')
        net=Formula(**meta['architecture'])
        values={}
        keys=set()
        for name,ref in net.state_dict().items():
            q=f.get_tensor(name)
            keys.add(name)
            if ref.ndim==2 and meta['precision']=='int8':
                keys.add(name+'.unit')
                step=f.get_tensor(name+'.unit')
                require(q.dtype==torch.int8 and step.dtype==torch.float32 and
                        step.shape==(q.size(0),1) and (step>0).all(),'bad quantization')
                q=q.float()*step
            require(q.shape==ref.shape and q.dtype==ref.dtype and torch.isfinite(q).all(),'tensor')
            if name in ('powers','units'):require(torch.equal(q,ref),'changed normalization')
            values[name]=q
        require(set(f.keys())==keys and meta['parameters']==count(net),'inventory')
        net.load_state_dict(values)
    return net.eval(),meta


class Dataset:
    def __init__(self,path,limit):
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        cfg=json.loads(db.execute('select meta from profile').fetchone()[0])
        require(cfg['code']==interpreter() and cfg['tags']==list(TAGS) and cfg['budget']==MAX,
                'incompatible traces')
        fit,dev=cfg['sizes']
        n=cfg['n']
        require(fit>0 and dev>0 and fit+dev==n,'folds')
        self.store={}
        where=0
        chunks=[]
        for j,m,h,v in db.execute('select i,count,digest,valueset from packets order by i'):
            x=zlib.decompress(v)
            require(sha(x)==h and j==where,'lost packet')
            chunks.append(h)
            with np.load(io.BytesIO(x),allow_pickle=False) as row:
                for k in ['y','q','attrs','semantic','tag','price']:
                    a=torch.from_numpy(row[k])
                    if k not in self.store:self.store[k]=torch.empty((n,*a.shape[1:]),dtype=torch.uint8)
                    require(a.dtype==torch.uint8 and len(a)==m,'sample')
                    self.store[k][j:j+m].copy_(a)
            where+=m
        require(where==n,'incomplete cache')
        self.train=torch.arange(fit)
        self.val=torch.arange(fit,n)
        if limit:
            prng=torch.Generator().manual_seed(1829)
            self.train=self.train[torch.randperm(fit,generator=prng)[:limit]]
            self.val=self.val[torch.randperm(dev,generator=prng)[:max(128,limit//10)]]
        self.seal=sha(raw([cfg,chunks,limit]))
        self.data=cfg
        db.close()

    def batches(self,indices,a,epoch,net=None):
        gen=torch.Generator().manual_seed(a.seed+1237*epoch)
        perm=indices.index_select(0,torch.randperm(len(indices),generator=gen))
        for j in range(0,len(perm),a.batch):
            ids=perm[j:j+a.batch]
            def take(k):return self.store[k].index_select(0,ids)
            goal=take('q')
            y=take('y')
            n=int((y!=STOP).sum(1).max())
            labels=y[:,:n].long()
            attrs=take('attrs')[:,:n]
            semantic=take('semantic')[:,:n]
            yield goal,labels,attrs,semantic,take('tag'),take('price')


def epoch(net,batches,opt=None):
    net.train(opt is not None)
    n=total=right=exact=loss=verify=price=0
    with torch.set_grad_enabled(opt is not None):
        for q,y,meta,s,tags,estimate in batches:
            previous=F.pad(y[:,:-1],(1,0),value=BEGIN)
            live=y!=STOP
            if opt is not None:opt.zero_grad(set_to_none=True)
            goal=net.read(q)
            logits,h,_=net(goal,previous,meta,s)
            count=int(live.sum())
            ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=STOP,reduction='sum')
            # Teach what behavior the proposed wiring supports, including
            # outcomes that the current request did not need.
            last=h[torch.arange(len(y)),live.sum(1)-1]
            full=((tags.unsqueeze(-1)>>net.powers)&1).reshape(-1,256).float()
            aux=F.binary_cross_entropy_with_logits(net.certificate(last),full,
                       pos_weight=full.new_tensor(24.))
            cost=F.smooth_l1_loss(net.value(goal).squeeze(-1),(estimate.float()-13.)/4.)
            if opt is not None:
                (ce/count+.12*aux+.1*cost).backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
                opt.step()
            same=(logits.detach().argmax(-1)==y)
            n+=len(y)
            total+=count
            loss+=float(ce.detach())
            verify+=float(aux.detach())*len(y)
            price+=float(cost.detach())*len(y)
            right+=int((same&live).sum())
            exact+=int((same|~live).all(1).sum())
    return dict(n=n,tokens=total,bits=round(loss/total/math.log(2),7),
                accuracy=round(right/total,7),exact=exact,certificate=round(verify/n,6),
                price=round(price/n,6))


def fit(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    require(a.batch>=2 and a.epochs>=1 and a.lr>0,'hyperparameters')
    t=time.process_time()
    data=Dataset(a.dataset,a.limit)
    net=Formula(a.width,a.depth,a.view)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.008,foreach=False)
    setup=dict(data=data.seal,parameters=count(net),source=code(),architecture=net.recipe,
         hyperparameters={k:getattr(a,k) for k in ('seed','lr','epochs','batch','limit')})
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    file=out/'resume.pt'
    record=dict(identity=sha(raw(setup)),setup=setup,history=[],weights={})
    print('run',record['identity'],setup,len(data.train),len(data.val),flush=True)
    def export(tag,k):
        for quant in (False,True):
            dst=out/(tag+('.int8' if quant else '')+'.safetensors')
            record['weights'][dst.name]=save(net,dst,dict(setup=setup,epoch=k),quant)
            test,meta=restore(dst)
            require(meta['parameters']==setup['parameters'],'export')
            if not quant:
                require(all(torch.equal(q,test.state_dict()[name]) for name,q in net.state_dict().items()),
                        'round trip error')
    if file.is_file():
        v=torch.load(file,map_location='cpu',weights_only=True)
        require(v['record']['setup']==setup,'cannot resume from other configuration')
        record=v['record']
        net.load_state_dict(v['model'])
        opt.load_state_dict(v['optimizer'])
        print('recovered',len(record['history']),flush=True)
    else:
        export('initial',0)
        record['initial']=epoch(net,data.batches(data.val,a,0))
        print('untrained',record['initial'],'cpu',round(time.process_time()-t,2),flush=True)
    best=min((item['dev']['bits'] for item in record['history']),default=1.e9)
    for k in range(1+len(record['history']),a.epochs+1):
        for group in opt.param_groups:
            group['lr']=a.lr*(.09+.91*math.cos(math.pi*.5*(k-1)/a.epochs)**2)
        before=time.process_time()
        wall=time.monotonic()
        steps=epoch(net,data.batches(data.train,a,k),opt)
        training=time.process_time()-before
        train_wall=time.monotonic()-wall
        valid=epoch(net,data.batches(data.val,a,0))
        row=dict(epoch=k,train=steps,dev=valid,train_cpu=training,train_wall=train_wall,
                 epoch_cpu=time.process_time()-before,epoch_wall=time.monotonic()-wall,
                 rss_kib=resource.getrusage(0).ru_maxrss)
        record['history'].append(row)
        if valid['bits']<best:
            best=valid['bits']
            export('selected',k)
            record['selected']=k
        if k in (1,3,6,12) and k<a.epochs:export('step'+str(k),k)
        temp=file.with_suffix('.tmp')
        torch.save(dict(record=record,model=net.state_dict(),optimizer=opt.state_dict()),temp)
        os.replace(temp,file)
        print(k,round(steps['bits'],5),valid,round(steps['tokens']/training),
              round(steps['tokens']/train_wall),round(row['epoch_cpu'],3),row['rss_kib'],flush=True)
        if a.pause==k:return
    export('final',a.epochs)
    fixed,meta=restore(out/'selected.int8.safetensors')
    record['quantized']=epoch(fixed,data.batches(data.val,a,0))
    record['cpu']=sum(r['epoch_cpu'] for r in record['history'])
    record['max_kib']=max(r['rss_kib'] for r in record['history'])
    (out/'metrics.json').write_bytes(raw(record)+b'\n')
    print('selected',record['selected'],record['quantized'],round(record['cpu'],3),record['max_kib'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('dataset','out'):p.add_argument(k,type=Path)
    p.add_argument('--view',choices=('blind','root','residual','swapped','local'),default='residual')
    for k,v in dict(width=96,depth=2,batch=256,lr=.004,seed=8964,epochs=16,pause=0,limit=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
