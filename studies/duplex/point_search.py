"""Cross the first-edit policy and the second gate pointer.

All policies start with exactly the same single-edit expansion. New
witnesses receive credit only beyond the disjunction of these direct
improvements. The reported budgets charge completed calls by processor
time or by the number of distinct terminal circuits actually simulated.
No CPU is shared across policies after the first expansion.
"""
from point_policy import (Path,raw,json,sha,np,torch,require,resource,sqlite3,Counter,
     Index,Potential,time,argparse,fee,key_for,ptr,C,HERE,Batch,SIZE,CELLS,array,
     lru_cache,code as model,zlib,restore,inputs,wiring,TYPES,SITES,KINDS,ACTIONS)
from edit_labels import branch
from precursor import parent,baseline
from scout import take,merge,strict,expand,update,improvement
from successor_set import front
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+(HERE/'scout.py').read_bytes()+model().encode())


def caps(b):
    """Upper bound on the expense of dispatching an address before
    deduplication, including a possible extra control variable."""
    n=len(b)
    sizes=b.acts[:,1].astype(np.int32)
    pins=b.acts[:,0].astype(np.int32)
    g=b.acts[:,4:].reshape(n,CELLS,4)
    fresh=(pins<11)[:,None]
    j=np.arange(SITES)[None,:]
    k=4+pins[:,None]+j
    terms=np.concatenate((2+(g[:,:,0]==2),np.zeros((n,1),np.int32)),axis=1)
    terms[j==sizes[:,None]]=2
    pairs=(k-1)*(k-2+2*fresh)//2
    w=k-1+fresh
    return np.stack((2*k+fresh,8*pairs,2*pairs,terms*(2*k-1+fresh),4*terms*w,terms*w,4*w,w),
                     axis=-1).reshape(n,ACTIONS)


def aim(x,seed,field,net,order,rng,take_n,diverse):
    if order in ('learn','hard','wide','cautious','constant'):
        if order=='constant':
            s=rng.random(len(x))
        else:
            inputs_=inputs(x,seed,field,net.schema['kind'])
            alpha={'wide':1.,'cautious':.12}.get(order,.55)
            s=net.utility(torch.from_numpy(inputs_),alpha)[0].numpy()
        if order=='hard':
            ready=(x.masks[:,0]&field.flag)==field.flag
            ready&=x.meta[:,0]<=seed[0].meta[0,0]
            s=np.where(ready,s,-np.inf)
        ranks=np.argsort(-s,kind='stable')
        if order=='hard':ranks=ranks[np.isfinite(s[ranks])]
    else:
        scores=baseline(x,seed,field)
        if order=='mix':
            keys=('halo4','halo0','repair','greedy','widest','retained')
            ranks=merge([np.argsort(-scores[k],kind='stable') for k in keys])
        else:ranks=np.argsort(-scores[order],kind='stable')
    return take(x,field,ranks,take_n,diverse)


def rule(m,data,valid,estimate):
    # A structural controller uses cone exclusivity, gate type and
    # fraction of the circuit reached by the changed value.
    cost=data[:,:,12]
    active=data[:,:,13]
    shared=data[:,:,6]
    ends=data[:,:,27:29].sum(2)
    if m=='struct':
        gate=.8*np.minimum(cost/3,4)+.4*active+.3*ends+.5*shared
        values=gate[:,:,None]+np.array([2.,.8,1.3,1.,.4,0.,.3,0.])
    elif m=='middle':
        strength=-4*np.abs(data[:,:,33]-.5)
        values=strength[:,:,None]+np.array([1.5,.6,.9,1.4,.3,0.,.25,0.])
    elif m=='cheap':values=-np.log(estimate.reshape(len(data),SITES,KINDS))
    else:raise ValueError(m)
    return np.where(valid,values,-1.e6).reshape(len(data),ACTIONS)


def steer(b,seed,field,net,method,rng):
    if method=='whole':return [None for _ in range(len(b))]
    data,a,m=wiring(b)
    ablation=method.split('_')[0]
    estimate=caps(b)
    if method in ('struct','middle','cheap'):scores=rule(method,data,m,estimate)
    elif method=='uniform':
        scores=np.where(m,rng.random(m.shape),-1.e6).reshape(len(b),ACTIONS)
    else:
        ctx=inputs(b,seed,field,net.schema['kind'])
        scores=net.locate(*map(torch.from_numpy,(ctx,data,a,m)),ablate=ablation).numpy()
        if ablation=='scramble':
            for row,active in zip(scores,m.reshape(len(b),-1),strict=True):
                row[active]=rng.permutation(row[active])
    if method.endswith('_tax'):scores=scores-.6*np.log(np.maximum(1,estimate))
    return np.argsort(-scores,axis=1,kind='stable')


@torch.inference_mode()
def dispatch(label,net,index,field,x,seed,random,a):
    clock=time.process_time
    t=clock()
    head,pointer=label.split('/')
    rng=np.random.default_rng(random)
    ids=aim(x,seed,field,net,head,rng,a.breadth,a.diverse)
    planning=clock()-t
    if not ids:return dict(plan=planning,point=0.,selected=0,calls=[],elapsed=planning)
    b=x.take(ids)
    order=steer(b,seed,field,net,pointer,rng)
    ranked=clock()-t
    used=0
    calls=[]
    whole=pointer=='whole'
    # Round robin: each selected intermediate gets a turn before
    # any one of them gets a deeper set of suggested locations.
    for start in range(0,1 if whole else a.depth,a.size):
        for j,i in enumerate(ids):
            key=key_for(b.acts[j])
            target=None if whole else order[j][start:start+a.size].tolist()
            if whole:y=index.rules.expand(key,31,16384)
            else:y=branch(index.rules,key,target)
            used+=len(y)
            entry=dict(first=i,addresses=target,attempts=len(y),total=used,
                   broken=bool(b.masks[j,0]&field.flag!=field.flag),
                   raised=bool(b.meta[j,0]>seed[0].meta[0,0]),
                   winners=strict(y,field))
            calls.append(entry)
            del y
            entry['elapsed']=clock()-t
            if used>=a.limit and entry['elapsed']>=a.seconds:break
        if used>=a.limit and calls[-1]['elapsed']>=a.seconds:break
    return dict(plan=planning,point=ranked-planning,selected=len(ids),calls=calls,elapsed=clock()-t)


def run_one(index,field,item,policies,a,j):
    t=time.process_time()
    key=bytes.fromhex(item['key'])
    source=parent(key,index)
    x,first=expand(index,field,key)
    first['cpu']=time.process_time()-t
    group={}
    # Randomize execution order, but keep random decisions coupled.
    seed=j*503+a.seed
    names=sorted(policies)
    for number in np.random.default_rng(seed).permutation(len(names)):
        k=names[number]
        label,net=policies[k]
        group[k]=dispatch(label,net,index,field,x,source,seed,a)
    return dict(parent=item,first=first,methods=group)


def evaluate(index,rows,by,take_n,save=None):
    before=index.labels()
    u=index.universe()
    common=index.fork()
    for row in rows:update(common,row['first']['witnesses'])
    start=common.labels()
    results={}
    for name in sorted(rows[0]['methods']):
        model=common.fork()
        counts=Counter()
        for r in rows:
            z=r['methods'][name]
            elapsed=z['plan']+z['point']
            helped=False
            first=set()
            for c in z['calls']:
                if c[by]>take_n:break
                elapsed=c['elapsed']
                first.add(c['first'])
                hit=any(price//1024<start[mask]//1024 for mask,price,_ in c['winners'])
                helped|=hit
                counts.update(requests=1,attempts=c['attempts'],solved=int(hit),
                              broken=int(hit and c['broken']),raised=int(hit and c['raised']))
                update(model,c['winners'])
            counts.update(seeds=int(helped),reached=len(first),cpu=elapsed,common=r['first']['cpu'],
                           setup=z['plan'],attention=z['point'])
        after=model.labels()
        results[name]=dict(gain=improvement(start,after,u),stats=dict(counts),labels=sha(after.tobytes()))
        if save:
            # The table rechecks every winning terminal circuit, not just
            # a checksum of the most profitable witness.
            model.audit()
            dest,stamp=save
            model.snapshot(dest/(name+'.json.gz'),dict(stamp=stamp,budget=take_n,unit=by,method=name))
    return dict(roots=len(rows),first=improvement(before,start,u),all=results)


def show(kind,r):
    print('budget',kind,r['roots'],r['first']['saved'],flush=True)
    for name,rec in r['all'].items():
        v=rec['gain']
        q=Counter(rec['stats'])
        print(name,v['saved'],v['lower'],q['seeds'],q['solved'],q['raised'],q['broken'],
             q['attempts'],round(q['cpu'],4),round(q['setup'],4),round(q['attention'],4),flush=True)


def main(a):
    t=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    table,_=Index.restore(a.index)
    field=Potential.make(table)
    banks=front(table,a.shuffle)
    group=banks[a.part][a.offset:a.offset+a.n]
    require(len(group)==a.n and a.n>=1 and a.offset>=0 and a.depth<=10 and
        a.breadth>=1 and 0<a.size<=a.depth and a.depth%a.size==0 and a.seconds>=0,'search limits')
    names={}
    nets={}
    checks={}
    for item in a.labels:
        name,network,policy=item.split(':')
        require(name.isidentifier() and name not in names,'name')
        if network=='none':
            net=None
        else:
            if network not in nets:
                p=a.models/(network+'.safetensors')
                net,spec=restore(p)
                job=json.loads((a.models/'job.json').read_bytes())
                require(spec['job']==sha(raw(job)) and spec['shuffle']==a.shuffle and
                   spec['index']==sha(a.index.read_bytes()),'weights or training source')
                seen=job['settings']['dev']
                require(not job['settings']['tail'] and (a.part==2 or
                    not {r['family'] for r in group}&{r['family'] for r in banks[1][:seen]}),
                    'validation reuse')
                nets[network]=net
                checks[network]=sha(p.read_bytes())
            net=nets[network]
        names[name]=(policy,net)
    require(all(0<v<=a.limit for v in a.steps) and all(0<u<=a.seconds for u in a.times),'report')
    settings={k:v for k,v in vars(a).items() if not isinstance(v,Path)}
    setup=dict(code=code(),index=sha(a.index.read_bytes()),cases=sha(raw(group)),settings=settings,weights=checks)
    a.out.mkdir(parents=True,exist_ok=True)
    d=sqlite3.connect(a.out/'decisions.sqlite')
    d.executescript('create table if not exists meta(id integer primary key, version blob);'
                    'create table if not exists cases(id integer primary key, payload blob);')
    with d:d.execute('insert or ignore into meta values(0,?)',(raw(setup),))
    require(d.execute('select version from meta where id=0').fetchone()[0]==raw(setup),'protocol change')
    print('experiment',sha(raw(setup)),round(time.process_time()-t,4),flush=True)
    rows=[]
    for j,item in enumerate(group):
        previous=d.execute('select payload from cases where id=?',(j,)).fetchone()
        if previous:r=json.loads(zlib.decompress(previous[0]))
        else:
            r=run_one(table,field,item,names,a,j)
            with d:d.execute('insert into cases values(?,?)',(j,zlib.compress(raw(r),4)))
        require(r['parent']==item,'wrong parent')
        rows.append(r)
        if j==0 or (j+1)%8==0:
            sizes=Counter()
            for tag,v in r['methods'].items():sizes[tag]=round(v['elapsed'],4)
            print('progress',j+1,dict(sizes),round(time.process_time()-t,3),
                resource.getrusage(0).ru_maxrss,flush=True)
    d.close()
    results={}
    for kind,limits in [('total',a.steps),('elapsed',a.times)]:
        for limit in limits:
            save=(a.out,sha(raw(setup))) if kind=='total' and limit==a.steps[-1] else None
            key=kind+str(limit)
            result=evaluate(table,rows,kind,limit,save)
            show(key,result)
            results[key]=result
    info=dict(setup=setup,results=results,current_s=time.process_time()-t,
                peak_kib=resource.getrusage(0).ru_maxrss)
    (a.out/'summary.json').write_bytes(raw(info)+b'\n')
    print('done',round(info['current_s'],3),info['peak_kib'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('index','models','out'):p.add_argument(k,type=Path)
    p.add_argument('--labels',nargs='+',required=True)
    p.add_argument('--steps',type=int,nargs='*',default=[8192,32768,65536])
    p.add_argument('--times',type=float,nargs='*',default=[.04,.1])
    p.add_argument('--part',type=int,choices=(1,2),default=1)
    p.add_argument('--diverse',choices=('exact','site','syntax'),default='exact')
    for k,v in dict(offset=232,n=64,seed=173,shuffle=9119,breadth=192,depth=8,size=2,
             limit=65536,seconds=.1).items():
        p.add_argument('--'+k,type=type(v),default=v)
    main(p.parse_args())
