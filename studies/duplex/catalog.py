"""Measure the available improvement from searching across programming goals.

Keep multiple ways to realize the same instruction set. Each proposal
sees the training population only. Dead ends can survive an intermediate
round even if they no longer implement any complete training example.
"""
from descend import (Spectrum,training,challenge,Program,fee,distance,Batch,tally,Counter,
        np,Path,sha,raw,unpack,pack,key_for,verify,require,cpu,time,read,restore,
        argparse,code as descent,json,sqlite3,zlib,resource,bits)
import gzip
import itertools


def code():return sha(Path(__file__).read_bytes()+descent().encode())


def load_seeds(a):
    data=training(a.src,a.book,a.n)
    profile=sorted({challenge(t) for r,v,p in data for t in v})
    rules=Spectrum.make(profile)
    required=[rules.target(v) for r,v,p in data]
    start={k for r,v,p in data for k in p}
    roots=[(p[0] if p else None) for r,v,p in data]
    return rules,np.array(required,np.uint64),sorted(start),roots


def summarize(b,targets):
    cost=fee(b.meta)
    exact=b.masks[:,0]
    best=[]
    use=[]
    for m in targets:
        choices=np.flatnonzero(exact&m==m)
        if len(choices):
            j=int(choices[cost[choices].argmin()])
            best.append(int(cost[j]))
            use.append(key_for(b.acts[j]))
        else:
            best.append(10**7)
            use.append(None)
    return np.array(best,np.int32),use


def report(stage,minimum,observed,pool,uses):
    delta=(minimum//1024)-(observed//1024)
    print(stage,'pool',pool,'applied',len(set(uses)),'costs',sorted(Counter(observed//1024).items()),
          'improved',int(np.sum(delta>0)),int(delta.sum()),flush=True)


def filter_choices(b,rules,common,moving,sharp=False):
    # Each instruction contributes at most one obligation. Collapse an
    # arbitrary number of identical controls before selecting the actions.
    valid=b.masks[:,0]
    complete=valid&common==common
    acceptable=bits(valid&common)>=max(int(common).bit_count()-1,1)
    near=(b.masks[:,2]&common==common)&acceptable
    usable=complete if sharp else (complete|near)
    require(len(b.meta)>0,'empty proposals')
    rate=bits(valid)
    price=fee(b.meta)
    mask=usable&(rate>=6)&(price<=48000)&(b.meta[:,6]<=4)
    ix=np.flatnonzero(mask)
    if not len(ix):return
    floor=price[ix]
    # At equal cost keep a limited number of distinct graphs. The
    # distance-one halo preserves distinct ways to repair an opcode.
    tag=(valid[ix]<<20)^(b.masks[ix,1]&((1<<20)-1))
    order=np.lexsort((floor,tag))
    seq=ix[order]
    ix=seq[np.r_[True,tag[order][:-1]!=tag[order][1:]]]
    for j in ix.tolist():
        label=int(valid[j])
        loss=int(price[j])
        if label in moving and loss>moving[label][0]+1200:continue
        key=key_for(b.acts[j])
        prior,store=moving.get(label,(loss,{}))
        if loss<prior:prior=loss
        store[key]=loss
        if len(store)>32:
            store={g:p for g,p in sorted(store.items(),key=lambda t:(t[1],t[0]))[:16] if p<=prior+1200}
        moving[label]=prior,store


def select(moving,done,rules,targets,rng,count):
    choices=sorted({k for x,items in moving.values() for k,v in items.items() if k not in done and v<=x+1200})
    if not choices:return []
    b=rules.evaluate(choices)
    a=b.masks[:,0]
    # Estimate potential demand. Look at every target but retain
    # rare capabilities. Avoid a policy that merely hoards the most
    # general but large circuits.
    possible=np.zeros(len(b))
    homes=np.zeros(len(b))
    for m in np.unique(targets):
        lack=bits(m&~a)
        possible+=1./(1+lack)**2
        homes+=(lack==0)
    f=fee(b.meta)/1024.
    useful=2.8*np.log1p(homes)+2*np.log1p(possible)+.7*bits(a)-f
    rarity=np.array([1./len(moving[int(k)][1]) for k in a])
    preferences=(useful,2*bits(a)-f,3*np.log1p(possible)-f,6*np.log1p(rarity)-f)
    answer={}
    for i,sc in enumerate(preferences):
        order=np.argsort(-(sc+rng.gumbel(size=len(b))*1.8),kind='stable')
        for j in order:
            answer[choices[j]]=None
            if len(answer)>=(i+1)*count//4:break
    return list(answer)[:count]


def save(path,meta,state,seen):
    text=raw(dict(meta=meta,round=state['round'],expanded=state['expanded'],
       cpu=state['cpu'],generation=state['generation'],attempts=state['attempts'],
       steps=state['steps'],done=sorted(k.hex() for k in seen),
       bank={k.hex():v for x,items in state['moving'].values() for k,v in items.items() if v<=x+1200}))
    tmp=path.with_suffix('.new')
    tmp.write_bytes(gzip.compress(text,compresslevel=2,mtime=0))
    tmp.replace(path)


def run(a):
    rules,targets,source,roots=load_seeds(a)
    orig=rules.evaluate(roots)
    minimum=fee(orig.meta)
    common=np.bitwise_and.reduce(targets)
    allseeds=rules.evaluate(source)
    quality,uses=summarize(allseeds,targets)
    report('starts',minimum,quality,len(source),uses)
    print('modes',rules.modes,'mandatory',int(common).bit_count(),'universe',
          len(np.unique(allseeds.masks[:,0])),flush=True)
    h=cpu()
    meta=dict(engine=code(),parents=a.n,forms=sha(raw([k.hex() for k in source])),
              targets=sha(targets.tobytes()),cap=a.cap,mask=a.mask,sharp=a.exact,seed=a.seed)
    start=0
    done=set()
    moving={}
    state=dict(expanded=0,generation=0,steps=[],attempts=0,cpu=0.,moving=moving)
    if a.out.is_file():
        earlier=json.loads(gzip.decompress(a.out.read_bytes()))
        require(earlier['meta']==meta,'incompatible resume')
        state.update({k:earlier[k] for k in ('expanded','steps','attempts','cpu','generation')})
        done={bytes.fromhex(k) for k in earlier['done']}
        prior=sorted(bytes.fromhex(k) for k in earlier['bank'])
        b=rules.evaluate(prior)
        for j,k in enumerate(prior):
            val=earlier['bank'][k.hex()]
            label=int(b.masks[j,0])
            current,table=moving.get(label,(val,{}))
            table[k]=val
            moving[label]=min(val,current),table
        start=earlier['round']+1
    else:filter_choices(allseeds,rules,common,moving,a.exact)
    s=state['cpu']
    for i in range(start,a.rounds):
        rng=np.random.default_rng(a.seed+i)
        chosen=select(moving,done,rules,targets,rng,a.cap)
        if not chosen:break
        issued=0
        for j,k in enumerate(chosen):
            x=rules.expand(k,a.mask,16384)
            filter_choices(x,rules,common,moving,a.exact)
            done.add(k)
            issued+=len(x)
        allkeys=sorted({k for price,items in moving.values() for k,v in items.items() if v<=price+1200}|set(source))
        current=rules.evaluate(allkeys)
        best,top=summarize(current,targets)
        require(np.all(best<=quality),'missing seed')
        state['steps'].append([int(x) for x in best])
        state.update(round=i,expanded=len(done),generation=len(moving),cpu=cpu()-h+s,attempts=state['attempts']+issued)
        report(i,minimum,best,len(allkeys),top)
        print('expanded',len(done),state['attempts'],len(moving),round(state['cpu'],3),
              resource.getrusage(0).ru_maxrss,flush=True)
        save(a.out,meta,state,done)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','out'):p.add_argument(k,type=Path)
    for k,v in dict(n=96,seed=12307,cap=128,rounds=12,mask=31).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--exact',action='store_true')
    run(p.parse_args())

