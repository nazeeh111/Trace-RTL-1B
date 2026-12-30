"""Build new instruction requests from settings of TRAIN-only programs.

Split canonical operation families before any augmented requests are
constructed. Reserve families under joint operand permutation, input phase,
result phase and state inversion. No prefix in training receives the truth
table of an internal audit operation. Program library overlap is deliberate
and measured separately. This is a test of specification generalization.
"""
from universe import *
from curriculum import save


def code():
    import universe
    return sha(Path(__file__).read_bytes()+universe.code().encode())


def orbit(t):
    # The state wire is special. It cannot exchange places with data.
    a,b=t
    group=[]
    for swap,phase in itertools.product(range(2),range(4)):
        idx=[(j&4)|(((j&1)<<1)|((j&2)>>1) if swap else j&3) for j in range(8)]
        def image(v):return sum(((v>>(k^phase))&1)<<j for j,k in enumerate(idx))
        p,q=image(a),image(b)
        for form in ((p,q),(255^p,q)):
            group.extend((form,reverse_state(form)))
    return min(group)


def split(candidates,prohibited):
    old=set(map(orbit,prohibited))
    held=set()
    dev=set()
    for t in candidates:
        k=orbit(t)
        if k in old:continue
        r=int(sha(raw(['operations.20261230',*k])),16)%10
        if r in (0,1):held.add(t)
        if r in (2,3):dev.add(t)
    fit=set(candidates)-held-dev
    a,b,c=(set(map(orbit,s)) for s in (fit,dev,held))
    require(not(a&b or a&c or b&c) and len(b) and len(c),'disjoint operation families')
    return fit,dev,held


def buckets(options,distribution,count,seed):
    # Spread the rarest examples over separate programs first, then use
    # several independent contexts for programs with many new settings.
    rng=random.Random('setting/%s'%seed)
    r=list(options)
    rng.shuffle(r)
    r.sort(key=distribution.__getitem__)
    size=max(1,(len(r)+count-1)//count)
    for j in range(size):
        choice=sorted(r[j::size])
        require(len(choice)<=count,'bank width')
        yield choice


def proof(d,ref,modes,old,base):
    x=d['x'][ref]
    n=int((x!=gen.END).sum())
    sample=x[None,:n+1].copy()
    state,v=gen.frontier(modes,sample,True)
    rows=np.arange(n)
    mask=int(v[0,n,gen.END])
    required=old|sum(1<<i for i in range(base,len(modes)))
    require(mask==required and (v[0,rows,x[:n]]&required==required).all()
            and np.array_equal(state[0,:n],d['state'][ref,:n]),'unsupported teaching sample')
    return v[0,:n].astype(np.uint32)


def sketch(a):
    t=cpu()
    boot()
    d,c,vocab,groups,inventory,ban,mask=seeds(a)
    BASE=len(vocab)
    freq=Counter(t for key,terms in inventory.values() for t in terms)
    pools=split(freq,ban)
    print('orbits',(len(set(map(orbit,ban)))),[(len(e),len(set(map(orbit,e))),sum(freq[i] for i in e))
              for e in pools],flush=True)
    rng=random.Random('spare.1')
    # Audit and development tasks differ from training in both operation
    # family and underlying demand. A witness proves solvability only.
    select=[defaultdict(dict) for _ in range(2)]
    known={}
    for m,fold,arm,rank,ref,fee in d['requests'].tolist():
        if not fold or arm!=1:continue
        if ref not in known:
            key=decode_key(d['x'][ref])
            known[ref]=set(additional(key,ban))
        for j,pool in enumerate(pools[1:]):
            for w in sorted(known[ref]&pool):
                select[j][w].setdefault(m,ref)
    tests=[]
    for j,distinct in enumerate(select):
        candidates=[]
        for w,rs in sorted(distinct.items()):
            items=list(rs.items())
            rng.shuffle(items)
            for k,(m,ref) in enumerate(items[:16]):
                candidates.append((k,rng.random(),[j,m,ref,*w]))
        tests.extend(z for k,l,z in sorted(candidates)[:512])
        print('held',j,len(distinct),len(candidates),flush=True)
    require(len(tests)>8 and set(r[0] for r in tests)=={0,1},'no prior audit')
    reverse=defaultdict(list)
    for m,r in groups.items():
        for k,(fee,rank) in r.items():
            reverse[k].append((m,rank))
    out=[]
    hits=[]
    ids=[]
    start=[0]
    catalog=[]
    for k,(ref,(key,terms)) in enumerate(inventory.items()):
        options=sorted(pools[0]&set(terms))
        for batch in buckets(options,freq,MAX-BASE,ref):
            modes=vocab+tuple(batch)
            h=proof(d,ref,modes,int(d['mask'][ref]),BASE)
            i=len(ids)
            hits.append(h)
            start.append(start[-1]+len(h))
            ids.append(ref)
            catalog.append(list(modes)+[(0,0)]*(MAX-len(modes)))
            for m,rank in reverse[ref]:out.append([i,m,rank,len(batch)])
        if k%200==0:print('checked',k,len(hits),len(out),round(cpu()-t,4),flush=True)
    features=np.asarray(ids)
    arrays=dict(x=d['x'][features],context=d['state'][features],info=d['info'][features],
            ref=features.astype(np.int32),catalog=np.asarray(catalog,np.uint8),
            hits=np.concatenate(hits+[np.zeros((1,gen.NT),np.uint32)]),
            offsets=np.asarray(start),queries=np.asarray(out,np.int32),
            audit=np.asarray(tests,np.int32))
    cfg=dict(engine=code(),teacher=digest(a.teachers),book=c['book'],tokens=c['tokens'],
            base=vocab,programs=len(inventory),banks=len(ids),queries=len(out),
            known=sorted(ban),partition=[sorted(e) for e in pools])
    h=save(a.out,cfg,arrays)
    print('archive',h,len(hits),len(out),len(tests),a.out.stat().st_size,
                round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        cfg=json.loads(f['config'].tobytes())
        require(cfg['engine']==code() and cfg['tokens']==gen.alphabet(),'changed teaching bank')
        return {k:f[k] for k in f.files if k!='config'},cfg


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('teachers','book','out'):p.add_argument(k,type=Path)
    sketch(p.parse_args())
