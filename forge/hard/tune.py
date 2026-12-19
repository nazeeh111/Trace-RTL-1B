"""Train on all valid next gates of cost-preferred, proven continuations.

A decision is a task and a partial program. For every verified completion at
that state, *every* remaining gate with live operands is an admissible first
move. Retain the cheapest witnessed continuation per move. Never treat an
unexplored action as a measured loss. Training inputs are only truth columns.
"""
from cuts import *
from mine import active,normalized,identity,cpu
from build import pack,features,simulate,load_model
from package import store,read as tensors,export
import hashlib,math,random
import numpy as np
import torch.nn.functional as F

def snapshot(source,solutions,stop):
    with sqlite3.connect(f'file:{source}?mode=ro',uri=True) as src:
        if src.execute('select max(seed) from tasks').fetchone()[0]<stop:raise ValueError('pending source')
        selected=src.execute('select id,seed,kind,split,problem,guarded from tasks where seed<? order by seed,id',(stop,)).fetchall()
    with sqlite3.connect(f'file:{solutions}?mode=ro',uri=True) as db:
        if db.execute('select max(seed) from attempts').fetchone()[0]<stop:raise ValueError('pending labels')
        records={i:rows for i,rows in db.execute('select id,programs from attempts where seed<?',(stop,))}
        labels={i:(a,s) for i,a,s in db.execute('select id,area,slack from prices')}
    if len(selected)!=len(records):raise ValueError('incomplete labels')
    seen=set()
    for tag,seed,kind,fold,raw,guard in selected:
        t=decode_task(raw)
        if tag in seen or identify(t)!=tag:raise ArithmeticError('invalid split')
        seen.add(tag)
        programs=[]
        for sol,ident,history in json.loads(records[tag]):
            if not verify(t,sol) or identity(normalized(sol,len(t.leaves)))!=ident:raise ArithmeticError('invalid solution')
            a,s=labels[ident]
            if s>=0:programs.append([sol,a,s,history])
        if t.budget<=1:raise ArithmeticError('unexpected easy task')
        yield tag,seed,kind,fold,t,guard,programs

def candidates(t,items):
    records=defaultdict(dict)
    n=len(t.leaves)
    for rank,(sol,area,slack,_) in enumerate(items):
        steps,root,inv=sol
        value=(rank,len(steps),area)
        if root!=n+len(steps)-1:raise ValueError('root')
        x=t.leaves
        for h,(a,b,k) in enumerate(steps[:-1]):
            # Only include states actually expanded by the decoder, and
            # stop at the first point where the exact last gate suffices.
            if complete(State(0,x,(),0.),t) is not None:break
            table=records[x]
            for i,j,op in steps[h:-1]:
                if j<len(x):
                    z=5*(i*len(x)+j)+op
                    table.setdefault(z,[]).append(value)
            x=x+(simulate(k,x[a],x[b],t.care),)
    return records

def preference(table):
    # A distinct minimum per objective is necessary. A gate in a costly
    # plan can also be in a much better plan.
    return {i:tuple(min(z) for z in zip(*rows)) for i,rows in table.items()}

def dataset(args):
    rows=defaultdict(list)
    stats=defaultdict(Counter)
    mark=hashlib.sha256()
    for tag,seed,kind,fold,t,guard,items in snapshot(args.source,args.solutions,args.stop):
        stats[fold]['all']+=1
        if not items:continue
        stats[fold]['solved']+=1
        if fold=='mixed':continue
        records=candidates(t,items)
        if not records:raise ArithmeticError('no actions')
        mark.update(tag.encode())
        for x,table in records.items():
            choices=preference(table)
            mark.update(repr((x,choices)).encode())
            a=[v[-1] for v in choices.values()]
            stats[fold]['states']+=1
            stats[fold]['decisive']+=min(a)!=max(a)
            rows[fold,len(x)].append((x,t,choices))
    return rows,dict(stats,manifest=mark.hexdigest())

def encode(rows,teacher,feature_count,base):
    mode={'first':0,'length':1,'area':2,'rank':2}[teacher]
    tensor=defaultdict(list)
    for (fold,n),part in sorted(rows.items()):
        for offset in range(0,len(part),160):
            batch=part[offset:offset+160]
            size=len(batch)
            words=max((t.care.bit_length()+63)//64 for _,t,_ in batch)
            x=pack((q for s,_,_ in batch for q in s),words).reshape(size,n,words)
            y=pack((t.target&t.care for s,t,_ in batch),words)
            mask=pack((t.care for _,t,_ in batch),words)
            feats=torch.from_numpy(features(x,y,mask,feature_count))
            target=torch.zeros(size,n*n*5)
            regret=torch.zeros_like(target)
            obs=torch.zeros_like(target)
            for i,(_,_,options) in enumerate(batch):
                best=min(v[mode] for v in options.values())
                minimum=min(v[-1] for v in options.values())
                for z,v in options.items():
                    target[i,z]=float(v[mode]==best)
                    regret[i,z]=(v[-1]-minimum)/minimum
                    obs[i,z]=1
            if target.sum(1).min()<1:raise ValueError('missing action')
            with torch.no_grad():prior=F.log_softmax(base(feats),1)
            tensor[fold,n].append([feats,target,obs,regret,prior])
    return {key:tuple(torch.cat(z,0) for z in zip(*seq)) for key,seq in tensor.items()}

def loss(model,x,target,obs,regret,prior,teacher,anchor):
    raw=model(x)
    logp=F.log_softmax(raw,1)
    good=target.bool()
    imitation=-torch.logsumexp(logp.masked_fill(~good,-1.e5),1)
    kl=(prior.exp()*(prior-logp)).sum(1)
    # A restricted listwise comparison with a proportional margin. The
    # candidate mask explicitly excludes gates without measured extensions.
    lifted=raw+(regret*6).clamp_max(3.)
    margin=torch.logsumexp(lifted.masked_fill(~obs.bool(),-1.e5),1)-torch.logsumexp(raw.masked_fill(regret.ne(0)|obs.eq(0),-1.e5),1)
    total=imitation+anchor*kl
    if teacher=='rank':total=total+.35*margin
    winner=target.gather(1,raw.argmax(1,keepdim=True)).flatten()
    best=regret.gather(1,raw.masked_fill(obs.eq(0),-1.e5).argmax(1,keepdim=True)).flatten()
    return total.mean(),torch.stack((total.detach(),imitation.detach(),margin.detach(),kl.detach(),winner,best),1)

def train(args):
    torch.set_num_threads(1)
    begin=time.monotonic();initial=cpu()
    args.out.mkdir(parents=True,exist_ok=True)
    base=load_model(args.init)
    header,_=tensors(args.init)
    if header['precision']!='float32':raise ValueError('train floating point')
    cfg=header['config']
    rows,stats=dataset(args)
    print('data',stats,'cpu',cpu()-initial,'wall',time.monotonic()-begin,flush=True)
    for teacher in args.teachers:
        tensors_by_key=encode(rows,teacher,cfg['features'],base)
        print('encoded',teacher,'cpu',cpu()-initial,'wall',time.monotonic()-begin,flush=True)
        for seed in args.seeds:
            d=args.out/(teacher+'-'+str(seed))
            d.mkdir(exist_ok=True)
            torch.manual_seed(seed)
            ctrl=dict(seed=seed,teacher=teacher,init=sha(args.init.read_bytes()),dataset=stats['manifest'],
                      epochs=args.epochs,lr=args.lr,anchor=args.anchor,stop=args.stop,batch=args.batch)
            ctrl['trainer']=sha(Path(__file__).read_bytes())
            model=load_model(args.init)
            opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.015)
            path=d/'resume.pt'
            epoch=steps=0;hist=[];prior=[0.,0.]
            if path.exists():
                saved=torch.load(path,map_location='cpu',weights_only=True)
                if saved['control']!=ctrl:raise ValueError('resume mismatch')
                model.load_state_dict(saved['weights'])
                opt.load_state_dict(saved['opt'])
                epoch,steps,hist,prior=(saved[k] for k in ('epoch','step','history','duration'))
                print('resume',teacher,seed,epoch,flush=True)
            start=cpu();wall=time.monotonic()
            def batches(fold,round_):
                keys=[k for k in tensors_by_key if k[0]==fold]
                if not keys:raise ValueError('empty split')
                rng=torch.Generator().manual_seed(round_+seed*9967)
                pending=[]
                for key in keys:
                    count=len(tensors_by_key[key][0])
                    ids=torch.randperm(count,generator=rng)
                    pending.extend([(key,i) for i in ids.split(args.batch)])
                random.Random(991*seed+round_).shuffle(pending)
                for key,ids in pending:
                    yield [v[ids] for v in tensors_by_key[key]]
            def summarize(metrics):
                return [round(float(v),6) for v in torch.cat(metrics).mean(0)]
            @torch.no_grad()
            def evaluate():
                model.eval()
                return summarize([loss(model,*sample,teacher,args.anchor)[1] for sample in batches('dev',0)])
            if epoch==0:
                hist.append(dict(epoch=0,dev=evaluate()))
                print('initial',teacher,hist[-1],flush=True)
            while epoch<min(args.epochs,args.until or args.epochs):
                model.train()
                metrics=[]
                for group in opt.param_groups:
                    group['lr']=args.lr*(.1+.9*math.cos(math.pi*epoch/(2*args.epochs))**2)
                for sample in batches('fit',epoch):
                    if len(sample[0])<3:continue
                    opt.zero_grad(set_to_none=True)
                    l,obs=loss(model,*sample,teacher,args.anchor)
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
                    metrics.append(obs)
                    steps+=1
                epoch+=1
                dev=evaluate()
                duration=[prior[0]+cpu()-start,prior[1]+time.monotonic()-wall]
                row=dict(epoch=epoch,steps=steps,fit=summarize(metrics),dev=dev,cpu=round(duration[0],4),
                         wall=round(duration[1],4),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                hist.append(row)
                if epoch%2==0 or epoch==args.until or epoch==args.epochs:
                    print(teacher,seed,json.dumps(row),flush=True)
                    tmp=d/'resume.pt.partial'
                    torch.save(dict(weights=model.state_dict(),config=cfg,step=steps,epoch=epoch,control=ctrl,
                                    duration=duration,history=hist,opt=opt.state_dict()),tmp)
                    tmp.replace(path)
            if epoch==args.epochs:
                export(path,d/'final.safetensors')
                export(path,d/'int8.safetensors',True)
                (d/'results.json').write_text(json.dumps(dict(control=ctrl,stats=stats,history=hist),indent=2)+'\n')
        del tensors_by_key

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','solutions','init','out'):p.add_argument(k,type=Path)
    p.add_argument('--teachers',nargs='+',choices=['first','length','area','rank'],default=['area','first','length','rank'])
    p.add_argument('--seeds',type=int,nargs='+',default=[83])
    p.add_argument('--stop',type=int,default=40)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--until',type=int)
    p.add_argument('--lr',type=float,default=.00016)
    p.add_argument('--anchor',type=float,default=.28)
    p.add_argument('--batch',type=int,default=64)
    train(p.parse_args())
