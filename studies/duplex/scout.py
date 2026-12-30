"""Whole-neighborhood versus sampled rollout transfer at a fixed edit budget.

Rank every legal first mutation, even those missing mandatory instructions.
Only fully typed witnesses with strict savings enter the cost ledger. Share
identical requests at analysis time while reporting per-method costs.
"""
from precursor import (Path,sha,torch,time,resource,raw,json,np,Index,Counter,Potential,
    restore,front,require,features,predict,baseline,parent,key_for,fee,sqlite3,
    code as learned,dataclass,unpack,math,zlib,argparse)
from lattice import improvement,envelope,transform
from successor_set import winners,salience,metrics
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+learned().encode())


def strict(x,field):
    profile=x.masks[:,0]
    price=fee(x.meta)
    keep=np.flatnonzero((profile&field.flag==field.flag)&(price//1024<field.price[profile]))
    if not len(keep):return []
    order=np.lexsort((price[keep],profile[keep]))
    s=profile[keep[order]]
    ix=keep[order[np.r_[True,s[1:]!=s[:-1]]]]
    return [[int(profile[i]),int(price[i]),key_for(x.acts[i]).hex()] for i in ix]


def take(x,field,order,budget,rule):
    seen=set()
    choices=[]
    left=[]
    for i in order:
        m=x.masks[i]
        f=x.meta[i]
        if rule=='syntax':tag=int(i)
        elif rule=='exact':tag=int(m[0]),int(f[0])
        elif rule=='site':tag=int(m[0]),int(f[0]),int(f[11])
        else:raise ValueError('diversity')
        if tag in seen:
            left.append(int(i))
            continue
        choices.append(int(i))
        seen.add(tag)
        if len(choices)==budget:return choices
    return (choices+left)[:budget]


def merge(ranks):
    # Round-robin is a classical portfolio independent of the network.
    n=len(ranks[0])
    chosen=np.zeros(n,bool)
    result=[]
    for row in zip(*ranks):
        for i in row:
            if not chosen[i]:
                result.append(i)
                chosen[i]=True
        if len(result)>=2048:break
    return result


def rank(name,policies,x,origin,scale,rng):
    t=time.process_time()
    if name in policies:
        net,config=policies[name]
        v,z=features(x,origin,scale,config['kind'])
        parts=dict(x=torch.from_numpy(v))
        if z is not None:parts.update(z=torch.from_numpy(z))
        s=predict(net,parts)
    elif name=='uniform':
        return rng.permutation(len(x)),time.process_time()-t
    else:
        scores=baseline(x,origin,scale)
        if name=='portfolio':
            keys=('halo4','halo0','repair','greedy','widest','retained')
            ranks=[np.argsort(-scores[k],kind='stable') for k in keys]
            order=merge(ranks)
            return order,time.process_time()-t
        s=scores[name]
    order=np.argsort(-s,kind='stable')
    return order,time.process_time()-t


def expand(index,bank,key):
    t=time.process_time()
    x=index.rules.expand(key,31,16384)
    keys=strict(x,bank)
    return x,dict(attempts=len(x),witnesses=keys,cpu=time.process_time()-t)


def capture(index,bank,item,models,args,j):
    t=time.process_time()
    key=bytes.fromhex(item['key'])
    rng=np.random.default_rng(args.seed+j*403)
    origin=parent(key,index)
    x,first=expand(index,bank,key)
    first['cpu']=time.process_time()-t
    results={}
    history={}
    for method in args.methods:
        t=time.process_time()
        order,duration=rank(method,models,x,origin,bank,rng)
        keep=take(x,bank,order,args.take,args.diverse)
        require(len(keep)==args.take and len(set(keep))==args.take,'action budget')
        elapsed=time.process_time()-t
        for i in keep:
            if i in history:continue
            proposed=key_for(x.acts[i])
            y,ex=expand(index,bank,proposed)
            history[i]=dict(ex,intermediate=proposed.hex(),kind=int(x.meta[i,10]),
                            broken=bool(x.masks[i,0]&bank.flag!=bank.flag),
                            raised=bool(x.meta[i,0]>origin[0].meta[0,0]))
            del y
        results[method]=dict(picks=keep,seconds=elapsed,order=duration)
    return dict(parent=item,first=first,methods=results,continuations={str(k):v for k,v in history.items()})


def update(dst,keys):
    added=0
    for mask,price,key in keys:
        if dst.cost[mask]>price:
            dst.cost[mask]=price
            dst.books[mask]=(bytes.fromhex(key),0)
            added+=1
    return added


def score(index,rows,names,top,target=0.):
    # Pool the bank only after every direct neighborhood has been evaluated.
    start=index.labels()
    U=index.universe()
    direct=index.fork()
    for row in rows:update(direct,row['first']['witnesses'])
    fixed=direct.labels()
    report=dict(roots=len(rows),direct=improvement(start,fixed,U),branches={})
    ledgers={k:direct.fork() for k in names}
    stats={k:Counter() for k in names}
    for row in rows:
        for name in names:
            book=ledgers[name]
            totals=stats[name]
            method=row['methods'][name]
            budget=target
            if target:budget-=method['seconds']
            totals.update(time_order=method['seconds'],time_first=row['first']['cpu'],
                     first=row['first']['attempts'])
            useful=broken=raised=0
            slots=0
            for i in method['picks'][:top]:
                entry=row['continuations'][str(i)]
                if target and entry['cpu']>budget:break
                budget-=entry['cpu']
                slots+=1
                improving=[m for m,p,key in entry['witnesses'] if p//1024<fixed[m]//1024]
                if improving:
                    useful+=1
                    broken+=int(entry['broken'])
                    raised+=int(entry['raised'])
                count=update(book,entry['witnesses'])
                totals.update(profiles=count,time_second=entry['cpu'],second=entry['attempts'])
            totals.update(slots=slots,helped=int(bool(useful)),solutions=useful,
                          helped_broken=broken,helped_raised=raised)
    for name in names:
        d=ledgers[name]
        metrics=stats[name]
        labels=d.labels()
        metrics.update(cpu=sum(metrics[k] for k in ('time_first','time_order','time_second')))
        report['branches'][name]=dict(added=improvement(fixed,labels,U),all=improvement(start,labels,U),
                 cpu=dict(metrics),hash=sha(labels.tobytes()))
    return report,ledgers


def show(rep,budget):
    print('budget',budget,'roots',rep['roots'],'direct',rep['direct']['saved'],flush=True)
    for name,d in rep['branches'].items():
        q=d['cpu']
        print(name,d['added']['saved'],d['added']['lower'],d['all']['saved'],q['helped'],q['helped_broken'],
              q['helped_raised'],round(q['cpu'],4),q.get('slots',0),q.get('second',0),flush=True)


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    index,meta=Index.restore(args.index)
    bank=Potential.make(index)
    groups=front(index,args.shuffle)
    require(args.part in (0,1) and 0<=args.skip and args.skip+args.n<=len(groups[args.part]) and
            args.n>=1 and args.take>=1 and args.batch>0,'group')
    points=groups[args.part][args.skip:args.skip+args.n]
    require(len(set(args.methods))==len(args.methods),'arms')
    models={}
    files={}
    for name in args.methods:
        path=args.learn/(name+'.safetensors')
        if path.is_file():
            model,info=restore(path)
            require(info['config']['sampling']['index']==sha(args.index.read_bytes()) and
                    info['config']['sampling']['seed']==args.shuffle,'wrong learning bank')
            if args.part==1:
                s=info['config']['settings']
                require(s['tail'] or args.skip>=s['dev'],'selection overlap')
            models[name]=(model,info)
            files[name]=sha(path.read_bytes())
    cfg=dict(index=sha(args.index.read_bytes()),policy=files,code=code(),parents=sha(raw(points)),
         settings={k:v for k,v in vars(args).items() if not isinstance(v,Path) and k!='batch'})
    args.out.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(args.out/'events.sqlite')
    db.executescript('create table if not exists setup(id integer primary key, spec blob);'
            'create table if not exists states(idx integer primary key, step blob);')
    with db:db.execute('insert or ignore into setup values(0,?)',(raw(cfg),))
    require(db.execute('select spec from setup').fetchone()[0]==raw(cfg),'resume')
    rows=[]
    print('start',sha(raw(cfg)),args.methods,round(time.process_time()-start,3),flush=True)
    for j,item in enumerate(points):
        prev=db.execute('select step from states where idx=?',(j,)).fetchone()
        if prev:r=json.loads(zlib.decompress(prev[0]))
        else:
            r=capture(index,bank,item,models,args,j)
            with db:db.execute('insert into states values(?,?)',(j,zlib.compress(raw(r),2)))
        rows.append(r)
        if j==0 or (j+1)%args.batch==0:
            print('progress',j+1,len(r['continuations']),sum(v['attempts'] for v in r['continuations'].values()),
                        round(time.process_time()-start,3),resource.getrusage(0).ru_maxrss,flush=True)
    reports={}
    for top in sorted(set([1,min(args.take,3),args.take])):
        rep,ledgers=score(index,rows,args.methods,top)
        show(rep,top)
        reports[str(top)]=rep
    for name,d in ledgers.items():
        # Independent exact word simulation rechecks signed coverage and fee.
        d.audit()
        d.snapshot(args.out/(name+'.json.gz'),dict(policy=name,setup=cfg))
    if args.budget:
        for limit in args.budget:
            r,_=score(index,rows,args.methods,args.take,limit)
            reports['cpu'+str(limit)]=r
            show(r,limit)
    output=dict(config=cfg,current_cpu=time.process_time()-start,peak_kib=resource.getrusage(0).ru_maxrss,
               reports=reports)
    (args.out/'results.json').write_bytes(raw(output)+b'\n')
    print('done',round(output['current_cpu'],4),output['peak_kib'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('index','learn','out'):p.add_argument(key,type=Path)
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--budget',type=float,nargs='+')
    p.add_argument('--diverse',choices=['exact','site','syntax'],default='exact')
    for key,v in dict(part=1,n=64,skip=96,take=10,seed=7751,batch=8,shuffle=9119).items():
        p.add_argument('--'+key,type=int,default=v)
    run(p.parse_args())
