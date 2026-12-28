"""Learn gate costs from differences between implementations of one function.

The split is by parent, across all three sources. No selection-fold or
transfer example is used even for validation here. Keep unresolved
physical labels missing. Never replace one with a synthetic multiplier.
"""
from observations import (Path,open_db,cpu,sha,raw,require,sqlite3,json,zlib,np,
           argparse,time,Counter,resource,buildouts)
from charges import (torch,nn,F,Charges,restore,export,code as representation)
from collections import defaultdict
from audit import write
import math,random


def code():return sha(Path(__file__).read_bytes()+representation().encode())


def placements(path):
    if not path:return {}
    d=open_db(Path(path))
    found={}
    for a,b,k,blob in d.execute('select parent,graph,trial,payload from vertices where trial=0'):
        v=json.loads(zlib.decompress(blob))
        require(v['graph']==b and (a,b) not in found,'duplicate')
        if buildouts.approved(v):
            x=v['physical']
            found[a,b]=[x['area'],2.-x['slack']]
    return found


def corpus(a):
    train=[]
    valid=[]
    manifest=[]
    seen=set()
    widths=Counter()
    for src in a.from_db:
        name,count,db,*route=src.split('=')
        require(name not in seen and len(route)<=1,'source')
        seen.add(name)
        d=open_db(Path(db))
        info=json.loads(d.execute('select info from protocol where idx=0').fetchone()[0])
        require(info['kind']==name,'wrong database')
        from observations import code as observed
        require(info['version']==observed(),'stale features')
        layout=placements(route[0]) if route else {}
        n=0
        for i,parent,tags,patterns in d.execute('select idx,parent,labels,patterns from examples where idx<? order by idx',(int(count),)):
            require(n==i,'missing data')
            n+=1
            data=json.loads(tags)
            slices=[]
            targets=[]
            heights=[]
            roles=[]
            use=[]
            first=0
            valid_row=int(parent[:10],16)%7==0
            keep=valid if valid_row else train
            for q in data:
                z=q['n']
                end=first+z
                if q['area'] is not None and z:
                    ext=layout.get((parent,q['graph']))
                    label=[q['area'],2.-q['slack'],*(ext or (0.,0.))]
                    require(min(label[:2])>0 and (not ext or min(ext)>0),'target')
                    targets.append(label)
                    heights.append(q['levels'])
                    roles.append(q['graph'])
                    use.append((first,end))
                    if ext:widths.update({('valid.' if valid_row else 'train.')+name:1})
                first=end
            if len(use)<2:continue
            buf=np.frombuffer(zlib.decompress(patterns),dtype=np.uint8).reshape(-1,48)
            require(len(buf)==first,'truncated')
            x=torch.from_numpy(np.concatenate([buf[j:k] for j,k in use]))
            sz=torch.tensor([k-j for j,k in use])
            y=torch.tensor(targets,dtype=torch.float32)
            manifest.append([name,i,parent,roles,sha(x.numpy().tobytes()),targets])
            keep.append((x,sz,torch.tensor(heights,dtype=torch.float32),y,parent,name))
        require(n==int(count),'incomplete dataset '+name+': '+str(n))
    return train,valid,dict(manifest=sha(raw(manifest)),routed=dict(widths),sources=[x.split('=')[:2] for x in a.from_db])


def batch(data,how,seed):
    z,count,level,target,parents,names=zip(*data,strict=True)
    s=torch.tensor([len(a) for a in count])
    y=torch.cat(target)
    if how=='shuffle':
        rows=[]
        for v,t,k in zip(target,parents,names,strict=True):
            order=list(range(len(v)))
            random.Random(str(seed)+'.'+t+'.'+k).shuffle(order)
            rows.append(v[order])
        y=torch.cat(rows)
    return torch.cat(z),torch.cat(count),torch.cat(level),s,y


def huber(delta):
    return F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none',beta=.055)


def group(x,idx,length):
    t=x.new_zeros(length,x.shape[1])
    return t.index_add_(0,idx,x)[idx]


def loss(pred,y,sizes,how):
    ids=torch.repeat_interleave(torch.arange(len(sizes)),sizes)
    # Paired log-differences eliminate a parent-specific additive bias.
    # Centering on the group mean is a linear-time all-pairs contrast.
    err=pred[:,:2].log()-y[:,:2].log()
    local=err-group(err,ids,len(sizes))/sizes[ids,None]
    main=2.*huber(local[:,0])+.55*huber(local[:,1])
    direct=1.6*huber(err[:,0])+.7*huber(err[:,1])
    value=(direct if how=='absolute' else main+.35*direct)
    result=(value/sizes[ids]).sum()/len(sizes)
    mask=y[:,2]>0
    if mask.any() and how!='mapping':
        # Learn only the missing post-route term, not an end-to-end
        # correction for an unrelated error in mapped area.
        phy=(pred[:,2:].log()-pred[:,:2].detach().log())[mask]
        gold=y[mask,2:].log()-y[mask,:2].log()
        e=phy-gold
        key=ids[mask]
        residual=e-group(e,key,len(sizes))/group(torch.ones_like(e),key,len(sizes))
        penalty=huber(e)+(.6 if how!='absolute' else 0.)*huber(residual)
        result=result+(penalty[:,0]+.35*penalty[:,1]).mean()
    return result


@torch.no_grad()
def report(data,output,total):
    offset=0
    for _,cnt,_,y,_,name in data:
        p=output[offset:offset+len(y)]
        offset+=len(y)
        for at,title in ((0,'mapped'),(2,'routed')):
            mask=y[:,at]>0
            if not mask.any():continue
            actual=y[mask,at:at+2]
            forecast=p[mask,at:at+2]
            area,delay=actual.T
            a,b=forecast.T
            n=len(a)
            terms=dict(count=n,area=float((a/area-1.).abs().sum()),time=float((delay-b).abs().sum()),
                        misses=int(((b<=2.)&(delay>2.)).sum()))
            if n>1:
                i,j=torch.triu_indices(n,n,1)
                delta=area[i]-area[j]
                guess=a[i]-a[j]
                terms.update(pairs=int((delta!=0).sum()),correct=int((delta*guess>0).sum()),
                      rows=1,regret=float(area[a.argmin()]/area.min()-1.),
                      size_regret=float(area[cnt[mask].argmin()]/area.min()-1.))
            for k in (title,title+'.'+name):total[k].update(terms)
    require(offset==len(output),'wrong group length')


def epoch(net,opt,rows,a,i):
    t=cpu()
    net.train(opt is not None)
    order=list(rows)
    if opt:random.Random(a.seed+100*i).shuffle(order)
    objective=0.
    stats=defaultdict(Counter)
    with torch.set_grad_enabled(opt is not None):
        for j in range(0,len(order),a.batch):
            pack=order[j:j+a.batch]
            x,count,level,s,y=batch(pack,a.method if opt else 'paired',a.seed)
            if opt:opt.zero_grad(set_to_none=True)
            output=net(x,count,level)
            f=loss(output,y,s,a.method)
            objective+=float(f.item())*len(pack)
            if opt:
                f.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
            else:report(pack,output,stats)
    return dict(total=objective/len(order),cost=cpu()-t,stats={k:dict(v) for k,v in stats.items()})


def describe(q):
    def short(r):
        r=Counter(r)
        return [r['count'],round(100*r['area']/r['count'],2),round(r['time']/r['count'],3),
                round(r['correct']/max(1,r['pairs']),3),
                round(100*r['regret']/max(1,r['rows']),3),round(100*r['size_regret']/max(1,r['rows']),3)]
    return [short(q['stats'][k]) for k in ('mapped','routed') if k in q['stats']]


def fit(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t=cpu()
    wall=time.monotonic()
    train,valid,stamp=corpus(a)
    require(train and valid and not ({r[-2] for r in train}&{r[-2] for r in valid}),'split')
    cfg=dict(stamp=stamp,code=code(),**{k:v for k,v in vars(a).items() if k not in ('from_db','out','stop')})
    model=Charges(a.width,a.depth,a.method!='local')
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.005)
    a.out.mkdir(exist_ok=True,parents=True)
    ck=a.out/'resume.pt'
    log=[]
    if ck.exists():
        data=torch.load(ck,weights_only=True,map_location='cpu')
        require(data['config']==cfg,'changed inputs')
        log=data['log']
        model.load_state_dict(data['model'])
        optimizer.load_state_dict(data['opt'])
        torch.random.set_rng_state(data['rng'])
    else:export(model,a.out/'initial.safetensors',cfg)
    sizes=dict(train=len(train),valid=len(valid),graphs=sum(len(q[1]) for q in train),
               gates=sum(len(q[0]) for q in train),parameters=sum(x.numel() for x in model.parameters()))
    print('start',sizes,stamp,a.method,len(log),flush=True)
    for i in range(len(log),a.epochs):
        for g in optimizer.param_groups:g['lr']=a.lr*(.1+.9*math.cos(math.pi*.5*i/a.epochs)**2)
        tr=epoch(model,optimizer,train,a,i)
        test=epoch(model,None,valid,a,i)
        log.append(dict(epoch=i,train=tr,test=test))
        print(i,round(tr['total'],4),round(test['total'],4),describe(test),round(tr['cost'],3),
             resource.getrusage(0).ru_maxrss,flush=True)
        tmp=ck.with_suffix('.tmp')
        torch.save(dict(config=cfg,model=model.state_dict(),opt=optimizer.state_dict(),
                     rng=torch.random.get_rng_state(),log=log),tmp)
        tmp.replace(ck)
        if a.stop==i+1:return
    for name in ('last','int8'):export(model,a.out/(name+'.safetensors'),cfg,name=='int8')
    checks={}
    for name in ('initial','last','int8'):
        path=a.out/(name+'.safetensors')
        net,meta=restore(path)
        require(meta['meta']==cfg,'model')
        q=epoch(net,None,valid,a,a.epochs)
        checks[name]=dict(checksum=sha(path.read_bytes()),validation=q)
        print(name,describe(q),flush=True)
    write(a.out/'training.json',dict(config=cfg,sizes=sizes,epochs=log,artifacts=checks,
        cpu=cpu()-t,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--from-db',action='append',required=True)
    p.add_argument('--method',choices=('paired','absolute','shuffle','mapping','local'),default='paired')
    for k,v in dict(width=32,depth=2,lr=.004,batch=16,epochs=24,seed=1331,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
