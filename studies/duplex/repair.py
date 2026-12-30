"""Learn from complete one-move continuations of proposed circuits.

An intermediate is allowed to fail every opcode. Teacher records use
exhaustive configuration tables for these machines. The value of a
prefix is the best achievable result at this *specific* repair horizon.
Tied outcomes only need one witness. Keep controls for catalog retrieval
and uninformed, cost-only or permuted-goal neural generation.
"""
from imagine import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as actor,Machine,STEPS,START,END,NT,META,
          alphabet,decode,outcome_set,stream,open_net,time,Corpus,goal,draw,fee,key_for,db_open,
          fetch,zlib,Domain,nearest,make,factors,defaultdict,dataclass,math)
from descend import distance,cheapest,bits,verify
from language import normalize
from capabilities import dataset
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+actor().encode())


def novelty(key,corpus):
    form=stream(unpack(key))[0]
    if form in corpus.syntax:return 0
    return 1 if bytes.fromhex(sha(outcome_set(key))) in corpus.outcomes else 2


def order(x,target,limit,rng):
    """Diversify cheap intermediate states. No lookahead here."""
    d=distance(x,target).astype(np.float32)
    f=fee(x.meta)/1024.
    pool=(x.meta[:,1]<=9)&(x.meta[:,6]<=6)
    valid=d[:,0]==0
    # Include a uniform component, and ensure that complete programs
    # can also enter the fix-up pass without drowning out failures.
    keep=[]
    unused=pool.copy()
    for weight,noise,where,num in (
           ([3.,3.,2.,1.],1.,valid,limit//8),
           ([1.,3.,3.,1.],1.,~valid,limit//4),
           ([4.,1.,1.,.25],1.6,~valid,limit//4),
           ([1.,2.,1.,.25],2.,pool,limit//4),
           ([0.,0.,0.,0.],100.,pool,limit)):
        score=f+d@np.array(weight)+noise*rng.gumbel(size=len(f))
        ix=np.flatnonzero(unused&where)
        q=ix[np.argsort(score[ix],kind='stable')[:min(num,limit-len(keep))]]
        keep.extend(q.tolist())
        unused[q]=False
    return np.array(keep,int)


def retrieve(corpus,mask,n,rng):
    ok=corpus.feasible&mask==mask
    d=bits(mask&~corpus.feasible)
    f=corpus.costs/1024.
    rank=f+4.*d+rng.gumbel(size=len(d))*2.
    keep=np.flatnonzero(ok)
    idx=keep[np.argsort(f[keep],kind='stable')[:min(n//4,32)]]
    rank[idx]=-1.e9+np.arange(len(idx))
    rows=corpus.table[np.argsort(rank,kind='stable')[:n]]
    return [pack(decode(bytes(q[q!=END]))) for q in rows]


def proposals(a,v,rules,net,meta,corpus,rng):
    demand=rules.target(v)
    if a.mode=='catalog':
        keys=retrieve(corpus,demand,a.draws,rng)
    else:
        goals=np.repeat(goal(v,meta['modes'])[None,:],a.draws,axis=0)
        keys,_=draw(net,meta['config'],goals,rng,a.mode,a.ceiling,a.temperature)
    return keys


def best(x,target,k0=None,f0=None):
    where=cheapest(x,target)
    if where is None:return k0,f0
    low=int(fee(x.meta[where:where+1])[0])
    if f0 is not None and f0<=low:return k0,f0
    return key_for(x.acts[where]),low


def walk(key,mask,rules,corpus,a):
    z=rules.evaluate([key])
    p=int(fee(z.meta)[0])
    live=bool(z.masks[0,0]&mask==mask)
    x=rules.expand(key,a.edit,16384)
    go,j=best(x,mask,key if live else None,p if live else None)
    h=dict(program=key.hex(),live=live,price=p,charge=len(x),
           missing=[int(mask&~int(u)) for u in z.masks[0]],novel=novelty(key,corpus),
           after=go.hex() if go is not None else None,value=j)
    if go is not None:
        h.update(novel_after=novelty(go,corpus))
    return h


def resolve(a,row,v,keys,rules,corpus,rng):
    m=rules.target(v)
    uniq=list(dict.fromkeys(keys))
    x=rules.evaluate(uniq)
    candidate,first=best(x,m)
    low=corpus.floor(m)
    chosen=order(x,m,a.repair,rng)
    steps=[walk(uniq[j],m,rules,corpus,a) for j in chosen]
    loss=first
    win=-1
    for i,s in enumerate(steps):
        if s['value'] is not None and (loss is None or s['value']<loss):
            loss=s['value']
            candidate=bytes.fromhex(s['after'])
            win=i
    checks={}
    if candidate is not None:
        # Independent slow matcher uses the complete original operation list.
        parent=unpack(candidate)
        table=parent.solve(v)
        require(all(table.values()),'repair missed an opcode')
        exact=assignments(parent,v)
        require(all(sorted(exact[k])==sorted(u) for k,u in table.items()),'configuration mismatch')
        use=verify(candidate,v)
        word=use.graph(row['width'],'linear')
        checks[sha(word.binary())]=word
    nodes=validate(v,row['width'],checks)
    return dict(parent=row['digest'],kind=row['family'],width=row['width'],mask=m,
        draw_hash=sha(raw([k.hex() for k in keys])),draws=len(keys),unique=len(x),
        valid=int((x.masks[:,0]&m==m).sum()),steps=steps,price=first,bank=low,
        top=loss,winner=win,result=None if candidate is None else candidate.hex(),
        novel=None if candidate is None else novelty(candidate,corpus),proof=nodes,graphs=sorted(checks))


def tally(r,d):
    steps=r['steps']
    d.update(n=1,draws=r['draws'],unique=r['unique'],valid=r['valid'],tried=len(steps),
             complete=sum(v['live'] for v in steps),
             mutations=sum(v['charge'] for v in steps),
             fixed=sum(v['value'] is not None and not v['live'] for v in steps),
             solved=int(r['top'] is not None),initial=int(r['price'] is not None),
             cpu=r['cpu'],generation=r['generation'])
    if r['top'] is None:return
    j=r['winner']
    d.update(lift=j>=0,rescue=j>=0 and not steps[j]['live'],out_of_bank=r['novel']==2)
    if r['bank'] is None:return
    left=r['bank'];right=r['top']
    d.update(pairs=1,cheaper=int(right<left),tie=int(right==left),
             improved=int(right//1024<left//1024),points=left//1024-right//1024,
             strict_novel=right//1024<left//1024 and r['novel']==2)


def context(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,trained=open_net(a.model)
    meta=trained['info']['recipe']
    data=training(a.src,a.book,a.end)
    rules=Spectrum.make(map(tuple,meta['modes']))
    require(all(challenge(t) in rules.modes for _,v,_ in data for t in v),'new opcode requires explicit extension')
    corpus=Corpus.make(a.corpus,a.scope,rules,meta)
    return data,net,meta,rules,corpus


def run(a):
    require(1<=a.draws<=4096 and 1<=a.repair<=a.draws and 0<=a.start<a.end,'range')
    data,net,meta,rules,corpus=context(a)
    cfg=dict(source=code(),modes=rules.modes,model=sha(a.model.read_bytes()),corpus=meta['corpus'],
             book=sha(raw(read(a.book))),settings={k:v for k,v in vars(a).items()
             if not isinstance(v,Path) and k not in ('start','end','step')})
    db=db_open(a.out,cfg)
    print('experiment',sha(raw(cfg)),cfg['settings'],flush=True)
    d=Counter()
    for j in range(a.start,a.end,a.step):
        row,v,_=data[j]
        ident=row['digest'],'train',j
        r=fetch(db,ident)
        if r is None:
            h=cpu()
            rng=np.random.default_rng(a.seed+int(row['digest'][:8],16))
            keys=proposals(a,v,rules,net,meta,corpus,rng)
            t=cpu()
            r=resolve(a,row,v,keys,rules,corpus,rng)
            r.update(cpu=cpu()-h,generation=t-h)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*ident,zlib.compress(raw(r))))
        require(r['parent']==row['digest'] and r['mask']==rules.target(v),'wrong graph')
        tally(r,d)
        if d['n']<=2 or d['n']%8==0:print(j,dict(d),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(d))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','corpus','model','out'):p.add_argument(k,type=Path)
    for k,v in dict(draws=256,repair=64,start=0,end=256,step=1,edit=31,temperature=.88,
                    ceiling=44,seed=1983).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--mode',choices=['catalog','normal','blind','flip'],default='normal')
    p.add_argument('--scope',choices=['fit','all'],default='all')
    return p


if __name__=='__main__':run(parser().parse_args())
