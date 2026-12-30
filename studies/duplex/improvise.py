"""Synthesize a programmable tree without retrieving the teacher expression.

Each sample starts with the clauses alone. The caller may enable a
prefix constraint or a grammar-only control. All samples, including
unconstrained ones, face an independent complete functional check.
"""
from proofnet import (torch,nn,F,Path,np,sha,raw,json,require,Library,score,restore,decode,
            truth_set,OPS,FEE,BEGIN,STOP,LENGTH,PINS,MAX,resource,time,Counter,defaultdict,
            lru_cache,code as weights,argparse,math,encode,unpack_masks,os)
from obligations import read_ledger
from intent import oracle
import gzip


def code():return sha(Path(__file__).read_bytes()+weights().encode())


@lru_cache(200000)
def certify(form):
    c=truth_set(form)
    price=sum(j*form.count(k) for j,k in zip(FEE,OPS))
    require(price<=MAX and form.count('p')<=PINS,'cap')
    return c,price


def checked(tokens,support,demand):
    form=decode(tokens)
    found,price=certify(form)
    require(found==int.from_bytes(support,'little'),'interpreters disagree')
    return (form,price) if all(not m or found&m for m in unpack_masks(demand)) else None


def untrained(ctx,style):
    if style=='uniform':
        return np.zeros((len(ctx),STOP),np.float32)
    require(style=='prior','invalid policy')
    # Prefer short trees. Treat every input as equally likely.
    base=np.array([0.]*6+[.38,-2.,-2.,-.1,-.35,-.95,-1.2,-.3,-.8],np.float32)
    return np.broadcast_to(base,(len(ctx),STOP))


@torch.inference_mode()
def synthesize(model,goals,draws=1,rng=None,temperature=.9,mask=True,rolled=False,
               inspector=None,limit=MAX):
    require(1<=draws<=256 and .05<=temperature<=5 and 0<limit<=MAX,'sampling')
    n=len(goals)
    require(n>0 and goals.flags['C_CONTIGUOUS'],'no problems')
    if rng is None:rng=np.random.default_rng(121)
    init=None
    if not isinstance(model,str):
        init=model.read(torch.from_numpy(goals.view(np.uint8)))
        if rolled:init=init.roll(1,0)
    else:require(not rolled,'no embeddings')
    ticks=n*draws
    # Generate common random numbers before filtering failures. The
    # first candidate is greedy. Others share draws between policies.
    noise=np.zeros((n,draws,LENGTH,STOP),np.float32)
    if draws>1:noise[:,1:]=rng.gumbel(size=(n,draws-1,LENGTH,STOP))*temperature
    noise=noise.reshape(ticks,LENGTH,STOP)
    queries=np.repeat(goals,draws,axis=0)
    rows=np.arange(ticks)
    if init is not None:init=init.repeat_interleave(draws,dim=0)
    out=np.full((ticks,LENGTH),STOP,np.uint8)
    prev=torch.full((ticks,1),BEGIN,dtype=torch.long)
    carry=None
    answers=[[None for _ in range(draws)] for i in range(n)]
    counts=Counter()
    symbols=1<<np.arange(STOP,dtype=np.uint16)
    t=time.process_time()
    for i in range(LENGTH+1):
        prefix=np.ascontiguousarray(out[rows,:i])
        x=queries[rows]
        ctx,semantic,legal,support=score(prefix,x,fee=limit,ignore=not mask)
        ready=legal==1<<STOP
        for k in np.flatnonzero(ready):
            u,d=divmod(int(rows[k]),draws)
            item=checked(prefix[k],support[k],x[k])
            require((item is not None or not mask) and (item is None or item[1]<=limit),
                    'masked generation unsound')
            answers[u][d]=item
            counts['solved' if item else 'invalid']+=1
        counts['dead']+=int((legal==0).sum())
        if inspector:
            can=inspector(prefix,x,legal,limit)
            require(np.all((can&legal)==can) and np.all(can[ready]==(1<<STOP)),'lookahead')
            counts['pruned']+=int(((legal!=0)&(can==0)).sum())
            legal=can
        active=np.flatnonzero((legal!=0)&~ready)
        if not len(active):break
        require(i<LENGTH,'unterminated')
        rows=rows[active]
        counts['tokens']+=len(rows)
        if init is not None:
            ids=torch.from_numpy(active)
            init=init.index_select(0,ids)
            if carry is not None:carry=tuple(t.index_select(1,ids) for t in carry)
            logits,_,carry=model(init,prev.index_select(0,ids),
                   torch.from_numpy(ctx[active,None]),torch.from_numpy(semantic[active,None]),carry)
            logits=logits[:,0].numpy()
            require(np.isfinite(logits).all(),'nonfinite policy')
        else:logits=untrained(ctx[active],model)
        valid=(legal[active,None]&symbols)!=0
        ranks=np.where(valid,logits+noise[rows,i],-np.inf)
        moves=ranks.argmax(-1)
        out[rows,i]=moves
        prev=torch.from_numpy(moves[:,None])
    require(sum(counts[k] for k in ('dead','solved','invalid','pruned'))==ticks,'accounting')
    counts['decoder_s']=time.process_time()-t
    return answers,counts


def statistic(answers,prices,teachers,families,budget):
    solved=meet=cheaper=matching=distinct=penalty=0
    report=defaultdict(list)
    for trials,goal,teacher,f in zip(answers,prices,teachers,families,strict=True):
        ok={formula:cost for formula,cost in trials[:budget] if formula is not None}
        best=min(ok.values(),default=MAX+1)
        solved+=int(bool(ok))
        meet+=int(best<=goal)
        cheaper+=int(best<goal)
        matching+=int(teacher in ok)
        distinct+=len(ok)
        penalty+=int(best-goal)
        report[f].append((bool(ok),best<=goal))
    macro=np.mean([np.mean(rows,axis=0) for rows in report.values()],axis=0).tolist()
    return dict(n=len(prices),families=len(report),k=budget,solved=solved,no_worse=meet,cheaper=cheaper,
                copied=matching,unique=distinct,excess_with_failure_at_18=penalty,
                macro=[round(x,6) for x in macro])


def solve_batch(policy,q,a,inspector=None):
    draws=a.draws
    chunks=[]
    total=Counter()
    t=time.process_time()
    rng=np.random.default_rng(a.sampling_seed)
    with torch.inference_mode():
        for i in range(0,len(q),a.batch):
            rows,count=synthesize(policy,q[i:i+a.batch],draws,rng,a.temperature,
                             a.mask!='none',a.roll,inspector)
            chunks.extend([r if r is not None else (None,None) for r in row] for row in rows)
            total.update(count)
    return chunks,dict(total,cpu=time.process_time()-t)


def recipe(a):
    checks=dict(source=code(),library=sha(a.lib.read_bytes()),data=sha(a.data.read_bytes()),
                policy=a.model if a.model in ('prior','uniform') else sha(Path(a.model).read_bytes()),
                settings={k:getattr(a,k) for k in
                     ('draws','sampling_seed','temperature','batch','mask','roll','limit','sample')})
    if a.mask=='bounded':
        import guidance
        checks['inspector']=guidance.code()
    return checks


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    config=recipe(a)
    seal=sha(raw(config))
    require(a.draws>=1 and a.batch>0 and a.limit>=0,'settings')
    require(a.partition=='validation' or a.freeze and
            seal in json.loads(a.freeze.read_bytes())['policies'],'only a frozen policy can run test')
    print(a.partition,seal,config,flush=True)
    q,labels,metadata=read_ledger(a.data,a.lib)
    ids=np.flatnonzero(labels[:,2]==(2 if a.partition=='test' else 1))
    ids=np.random.default_rng(a.sample).permutation(ids)
    if a.limit:ids=ids[:a.limit]
    x=q[ids]
    net=a.model
    if net not in ('prior','uniform'):
        net,meta=restore(Path(net))
        print(meta['architecture'],meta['parameters'],meta['info']['epoch'],flush=True)
    look=None
    if a.mask=='bounded':
        import guidance
        look=guidance.inspect
    rows,stats=solve_batch(net,x,a,look)
    # Load all teacher expressions AFTER generation, for scoring only.
    lib=Library.read(a.lib)
    goals=labels[ids,1].tolist()
    prices=[lib.rows[k].price for k in goals]
    teachers=[lib.rows[k].form for k in goals]
    with np.load(a.data,allow_pickle=False) as bundle:
        groups=unpack_masks(bundle['groups'][labels[ids,0]])
    metrics=[]
    for k in sorted(set(j for j in [1,2,4,8,16,32,64,128,a.draws] if j<=a.draws)):
        row=statistic(rows,prices,teachers,groups,k)
        metrics.append(row);print(row)
    info=dict(id=seal,config=config,partition=a.partition,metrics=metrics,stats=stats,
              indices=ids.tolist(),samples=rows,price=prices,targets=teachers,
              family=[format(v,'064x') for v in groups],
              cpu=time.process_time()-start,peak_kib=resource.getrusage(0).ru_maxrss)
    print(stats,round(info['cpu'],3),info['peak_kib'],flush=True)
    out=a.out.with_suffix('.part')
    out.write_bytes(gzip.compress(raw(info),compresslevel=4,mtime=0))
    os.replace(out,a.out)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lib','data','out'):p.add_argument(k,type=Path)
    p.add_argument('model',help='safetensors file, uniform or prior')
    p.add_argument('--partition',choices=('validation','test'),default='validation')
    p.add_argument('--freeze',type=Path)
    p.add_argument('--roll',action='store_true')
    p.add_argument('--mask',choices=('prefix','none','bounded'),default='prefix')
    for k,v in dict(draws=16,sampling_seed=10413,sample=745,temperature=.82,batch=64,limit=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    return p


if __name__=='__main__':run(parser().parse_args())

