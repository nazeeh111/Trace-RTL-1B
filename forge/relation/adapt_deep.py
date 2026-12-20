"""Fit the residual gate generator with full-stack and compact controls."""
from deep import *
from bank import stamp,unpack
from collections import Counter,defaultdict
from dataclasses import dataclass
import argparse,json,resource,time,sqlite3,random

@dataclass
class Sample:
    seed:int
    tokens:torch.Tensor
    values:dict

def data(path,stop):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    source,decoder,num=db.execute('select * from meta').fetchone()
    if source!=stamp() or db.execute('select max(seed) from houses').fetchone()[0]<stop:raise ValueError('incomplete bank')
    inputs=defaultdict(list)
    info=Counter()
    fingerprint=hashlib.sha256()
    rows=db.execute('select seed,fold,kind,context,n,signature from houses where seed<? order by seed',(stop,)).fetchall()
    for seed,fold,kind,raw,count,ident in rows:
        if (kind in ('blend','mix'))!=(fold=='mixed'):raise ArithmeticError('family contamination')
        context=torch.from_numpy(np.frombuffer(raw,np.float32).copy().reshape(3,18))
        features={}
        a=0
        for n,m,obs in db.execute('select n,actions,data from rows where seed=? order by n',(seed,)):
            x,y=unpack(obs)
            if len(x)!=m*n*(n-1)*5//2:raise ValueError('size')
            features[n]=(torch.from_numpy(x.copy()),torch.from_numpy(y.copy()).bool())
            a+=m
        if not features:continue
        inputs[fold].append(Sample(seed,context,features))
        info[fold]+=1
        info[fold+'_tasks']+=count
        info[fold+'_states']+=a
        fingerprint.update(ident.encode())
    db.close()
    if min(len(inputs[x]) for x in ('fit','dev','mixed'))<2:raise ValueError('split')
    return inputs,dict(info,manifest=fingerprint.hexdigest(),decoder=decoder,samples=num)

def pack(rows):
    token=torch.stack([r.tokens for r in rows])
    values=[];owners=[];targets=[];sizes=[]
    by_size=defaultdict(list)
    for i,r in enumerate(rows):
        for n,item in r.values.items():by_size[n].append((i,item))
    for n,part in sorted(by_size.items()):
        size=5*n*(n-1)//2
        total=sum(len(x) for i,(x,y) in part)
        sizes.append((total,size))
        for i,(x,y) in part:
            values.append(x)
            owners.append(torch.full((len(x),),i,dtype=torch.long))
            targets.append(y)
    return token,torch.cat(values),torch.cat(owners),torch.cat(targets),sizes

def calibrate(net,train):
    tokens=torch.stack([r.tokens for r in train])
    net.center.copy_(tokens.mean(0))
    net.spread.copy_(tokens.std(0).clamp_min(.05))
    parts=torch.cat([x[::10,1:].float() for row in train for x,_ in row.values.values()])
    net.average.copy_(parts.mean(0));net.sigma.copy_(parts.std(0).clamp_min(.08))

def loss(scores,features,target,layout,anchor):
    terms=[];acc=[];mass=[];offset=0
    for length,size in layout:
        r=slice(offset,offset+length);offset+=length
        logits=scores[r].view(-1,size);y=target[r].view(-1,size)
        logp=logits.log_softmax(1)
        cost=-logp.masked_fill(~y,-1.e4).logsumexp(1)
        with torch.no_grad():
            good=y.gather(1,logits.topk(min(5,size),1).indices)
            base=features[r,0].float().reshape(-1,size).log_softmax(1)
        kl=F.kl_div(logp,base,log_target=True,reduction='none').sum(1)
        terms.append(cost+anchor*kl)
        acc.append(torch.stack([cost.detach(),good[:,0],good.any(1),kl.detach()],1))
    return torch.cat(terms).mean(),torch.cat(acc)

def summarize(pieces):
    x=torch.cat(pieces)
    return dict(zip(['loss','top1','top5','kl'],[round(float(v),6) for v in x.mean(0)]),states=len(x))

@torch.no_grad()
def metrics(net,items,backbone,mode,batch,cache=None):
    net.eval();obs=[]
    for i in range(0,len(items),batch):
        group=items[i:i+batch]
        profiles,x,index,y,layout=pack(group)
        if mode=='shuffle':profiles=profiles.roll(1,0)
        if mode=='prior':z=x[:,0].float()
        else:
            c=net.condition(profiles,backbone,remove=mode=='remove',off=mode=='off')
            z=net.score(x,index,c)
        obs.append(loss(z,x,y,layout,0.)[1])
    return summarize(obs)

def save_state(path,state):
    tmp=path.with_suffix('.partial')
    torch.save(state,tmp)
    tmp.replace(path)

def track():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def train(args):
    torch.set_num_threads(args.threads)
    start=time.process_time();begin=time.monotonic()
    samples,info=data(args.source,args.stop)
    print('data',info,'cpu',round(time.process_time()-start,3),'wall',round(time.monotonic()-begin,3),track(),flush=True)
    model=None
    for name in args.modes:
        torch.manual_seed(args.seed)
        d=args.out/(name+'-'+str(args.seed));d.mkdir(exist_ok=True,parents=True)
        cfg=dict(mode=name,h=args.hidden,rank=args.rank)
        net=Network(**cfg)
        calibrate(net,samples['fit'])
        control={k:getattr(args,k) for k in ('seed','stop','epochs','batch','lr','adapt_lr','threads','anchor')}
        meta=dict(kind='conditional-rel-v1',config=cfg,control=control,code=code(),decoder=info['decoder'],
                  manifest=info['manifest'],backbone=REV if net.context else None,
                  parameters=sum(v.numel() for v in net.parameters()))
        hp=[];lp=[]
        for k,v in net.named_parameters():
            (lp if k.startswith('adapters.') else hp).append(v)
        groups=[dict(params=hp,lr=args.lr)]
        if lp:groups.append(dict(params=lp,lr=args.adapt_lr))
        opt=torch.optim.AdamW(groups,lr=args.lr,betas=(.9,.98),weight_decay=.01)
        state=d/'resume.pt'
        epoch=updates=cursor=0;hist=[];best=math.inf;prior=[0.,0.];partial=[]
        if state.is_file():
            old=torch.load(state,weights_only=True,map_location='cpu')
            if meta!=old['meta']:raise ValueError('resume mismatch')
            net.load_state_dict(old['weights']);opt.load_state_dict(old['opt'])
            prior=old['duration'];best=old['best'];hist=old['history']
            epoch=old['epoch'];cursor=old['cursor'];updates=old['step'];partial=old['partial']
            print(name,'resume',epoch,updates,cursor,flush=True)
        else:store(d/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
        if net.context and model is None:
            cpu=time.process_time();w=time.monotonic()
            model=Backbone(args.base)
            print('loaded',REV,round(time.process_time()-cpu,3),round(time.monotonic()-w,3),
                  'frozen block parameters',sum(t.numel() for b in model.layers for t in b.values()),track(),flush=True)
        t=time.process_time();wall=time.monotonic()
        def timer():return [prior[0]+time.process_time()-t,prior[1]+time.monotonic()-wall]
        def snapshot():
            save_state(state,dict(meta=meta,weights=net.state_dict(),opt=opt.state_dict(),epoch=epoch,cursor=cursor,
                       step=updates,history=hist,best=best,duration=timer(),partial=partial))
        if not hist:
            init=metrics(net,samples['dev'],model,'prior',args.batch)
            hist.append(dict(epoch=0,prior=init))
            print(name,'prior',init,'parameters',meta['parameters'],flush=True)
        while epoch<args.epochs:
            train=list(samples['fit'])
            random.Random(5027*args.seed+epoch).shuffle(train)
            net.train()
            while cursor<len(train):
                elapsed=(epoch+cursor/len(train))/args.epochs
                for i,g in enumerate(opt.param_groups):
                    g['lr']=[args.lr,args.adapt_lr][i]*(.12+.88*math.cos(math.pi*elapsed*.5)**2)
                ids=train[cursor:cursor+args.batch]
                profiles,x,index,y,layout=pack(ids)
                opt.zero_grad(set_to_none=True)
                mod=net.condition(profiles,model)
                z=net.score(x,index,mod)
                l,stats=loss(z,x,y,layout,args.anchor)
                l.backward()
                norm_g=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True))
                if lp and updates==0:
                    per_layer=[sum(float(p.grad.norm()) for p in op.b.values()) for op in net.adapters]
                    if min(per_layer)<=0:raise ArithmeticError('missing layer gradient')
                    hist[0]['adapter_gradient_norm_sums']=per_layer
                opt.step()
                cursor+=len(ids);updates+=1
                partial.append(stats.detach())
                if updates==1 or updates%args.every==0 or updates==args.until:
                    tm=timer()
                    print(name,updates,'epoch',epoch+1,'seen',cursor,'loss',round(float(l.detach()),5),
                          'norm',round(norm_g,4),'cpu',round(tm[0],3),'wall',round(tm[1],3),track(),flush=True)
                    snapshot()
                if updates==args.until:return
            dev=metrics(net,samples['dev'],model,'normal',args.batch)
            epoch+=1;cursor=0
            if dev['loss']<best:
                best=dev['loss']
                store(d/'best.safetensors',net.state_dict(),dict(meta,epoch=epoch))
            c,w=timer()
            hg=dict(epoch=epoch,step=updates,train=summarize(partial),dev=dev,cpu=round(c,4),wall=round(w,4),rss_kib=track())
            hist.append(hg)
            print(name,json.dumps(hg),flush=True)
            partial=[]
            snapshot()
        store(d/'final.safetensors',net.state_dict(),dict(meta,epoch=epoch))
        header,chosen=read(d/'best.safetensors')
        net.load_state_dict(chosen)
        metrics_all={}
        for arm in ['prior','normal','shuffle','remove','off']:
            if arm=='remove' and name!='deep' or arm in ('shuffle','off') and name=='off':continue
            metrics_all[arm]=metrics(net,samples['mixed'],model,arm,args.batch)
            print(name,'mixed',arm,metrics_all[arm],flush=True)
        cpu,real=timer()
        (d/'results.json').write_text(json.dumps(dict(meta=header,stats=info,history=hist,mixed=metrics_all,
                  end_cpu=round(cpu,3),end_wall=round(real,3),rss_kib=track()),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','base','out'):p.add_argument(k,type=Path)
    p.add_argument('--modes',nargs='+',choices=['deep','fixed','off','local'],default=['off','local','deep','fixed'])
    for k,v in dict(stop=200,seed=911,epochs=10,until=0,rank=4,hidden=32,batch=24,threads=1,every=5).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.006)
    p.add_argument('--adapt-lr',type=float,default=.00036)
    p.add_argument('--anchor',type=float,default=.25)
    train(p.parse_args())
