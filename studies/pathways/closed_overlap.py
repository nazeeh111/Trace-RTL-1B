"""Outcome-free relations between candidate graphs for blind search.

Measure exact structural overlap, truth-function overlap and whether two
programs expose the same internal differences under a pin flip. No
implementation result or netlist digest is used here.
"""
import closed_potential as model
from closed_potential import (Cases,Path,check,raw,sha,cpu,resource,freeze,torch,np,json,
                              S,T,K,D,argparse)
from specification import axes
from itertools import combinations

MAX=13
EXTRA=11
NODE=2*(D+EXTRA)
KINDS=6
PAIR=KINDS*3+8


def code():return sha(Path(__file__).read_bytes()+model.code().encode())


def signals(x,edge,bank):
    """A canonical AIG numbering across all alternatives under one parent."""
    m=len(x)
    n=int(x[:,2].sum())
    sets=[set() for _ in range(KINDS)]
    if n==0:
        check(not x.any(),'trivial graph')
        return sets,()
    check(3<=n<=8,'decoder dimensions')
    mask,variables=axes(n)
    values=list(variables)
    names=list(range(n))
    sources=[None]*n
    dep=[1<<i for i in range(n)]
    outs=[]
    def value(q,array):return array[q>>1]^(mask if q&1 else 0)
    for i,row in enumerate(x):
        if i>=n:
            u,v=np.flatnonzero(edge[i]).tolist()
            check(0<=u<v<i,'folded edges')
            a,b=2*u+int(edge[i,u]<0),2*v+int(edge[i,v]<0)
            sources.append((a,b))
            dep.append(dep[u]|dep[v]|(1<<i))
            values.append(value(a,values)&value(b,values))
            key=tuple(sorted((2*names[u]+(a&1),2*names[v]+(b&1))))
            canonical=bank.setdefault(key,8+len(bank))
            names.append(canonical)
            sets[0].add(canonical)
            if row[S+T]:sets[1].add((canonical,int(row[S+T+8])))
            if row[1]==.25:sets[2].add(canonical)
            sets[3].add(min(values[-1],values[-1]^mask))
        if row[13]:outs.append(2*i)
        if row[14]:outs.append(2*i+1)
    check(len(values)==m and outs,'missing terminals')
    # The same unobserved truth-table bits can differ without changing
    # a reachable output. Normalize the two observable polarities.
    for i in range(n,m):
        now=values.copy()
        now[i]^=mask
        for j in range(i+1,m):
            if dep[j]>>i&1:
                a,b=sources[j]
                now[j]=value(a,now)&value(b,now)
        witness=0
        for r in outs:witness|=values[r>>1]^now[r>>1]
        sets[4].add(witness)
        sets[5].add(tuple(sorted((witness&values[i],witness&~values[i]))))
    return sets,tuple(sorted(2*names[r>>1]+(r&1) for r in outs))


def similar(a,b):
    common=len(a&b)
    total=len(a)+len(b)-common
    return (1.-common/total if total else 0.,
            (len(a)-common)/max(1,len(a)),(len(b)-common)/max(1,len(b)))


def encode(data):
    n=len(data.rows)
    features=np.zeros((n,MAX,NODE),np.float16)
    pairs=np.zeros((n,MAX,MAX,PAIR),np.float16)
    live=np.zeros((n,MAX),bool)
    prices=np.zeros((n,MAX,2),np.float32)
    x=data.x.numpy()
    edge=data.edge.numpy()
    addr=data.address.numpy()
    sizes=data.sizes.numpy()
    static=data.static.numpy()
    for i,row in enumerate(data.rows):
        labels=[]
        stats=[]
        bank={}
        seen=set()
        for j,c in enumerate(row['cells']):
            at=addr[i,j]
            m=int(sizes[at])
            nodes=x[at,:m].astype(np.float32)
            e=edge[at,:m,:m]
            sign,terminal=signals(nodes,e,bank)
            labels.append((sign,terminal))
            area,start,final,size,depth=static[i,j]
            local=c['flow'][0]
            prices[i,j]=(area,local)
            distinct=c['full'] not in seen
            seen.add(c['full'])
            live[i,j]=distinct
            levels=len(c['gate'][0])/10
            meta=[area/240,start/240,final/240,size/128,depth/16,local/100,
                  levels,sum(k==4 for _,_,k in c['gate'][0])/8,
                  len(sign[0])/48,len(sign[1])/36,len(sign[2])/16]
            desc=np.concatenate([nodes.mean(axis=0),np.asarray(meta,np.float32)])
            stats.append(desc)
            features[i,j]=np.concatenate([desc,desc-stats[0]])
        for j,k in combinations(range(len(labels)),2):
            a,u=labels[j]
            b,v=labels[k]
            similar_sets=np.asarray([similar(x,y) for x,y in zip(a,b,strict=True)],np.float32)
            difference=np.abs(stats[j]-stats[k])
            extras=[float(u==v),difference[:S].mean(),difference[S:S+T].mean(),
                    difference[S+T:D].mean(),difference[D],difference[D+3],
                    difference[D+4],difference[D+5]]
            pairs[i,j,k]=np.concatenate([similar_sets.ravel(),extras])
            pairs[i,k,j]=np.concatenate([similar_sets[:,[0,2,1]].ravel(),extras])
    check(np.isfinite(features).all() and np.isfinite(pairs).all() and np.isfinite(prices).all(),
          'non-finite representation')
    return dict(x=features,pairs=pairs,live=live,prices=prices)


def read(folder,fold,plan):
    path=folder/(fold+'.npz')
    with np.load(path,allow_pickle=False) as f:
        info=json.loads(f['header'].tobytes())
        data={k:f[k] for k in f if k!='header'}
    check(info['engine']==code() and info['fold']==fold and info['plan']==plan and
          info['content']==model.q.checksum(data),'changed presentation')
    return data,sha(raw(info))


def make(a,fold):
    t=cpu()
    data=Cases(a.input,a.features,fold)
    arrays=encode(data)
    tag=dict(engine=code(),features=data.source,plan=data.plan,
             content=model.q.checksum(arrays),fold=fold)
    a.out.mkdir(exist_ok=True,parents=True)
    path=a.out/(fold+'.npz')
    if path.exists():
        _,digest=read(a.out,fold,data.plan)
        check(digest==sha(raw(tag)),'different graph input')
    else:
        tmp=path.with_suffix('.writing')
        with tmp.open('wb') as f:np.savez_compressed(f,header=np.frombuffer(raw(tag),np.uint8),**arrays)
        tmp.replace(path)
    print('relations',fold,sha(raw(tag)),int(arrays['live'].sum()),round(cpu()-t,3),
          resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','features','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--folds',choices=('fit','dev'),nargs='+',default=('fit','dev'))
    args=ap.parse_args()
    freeze()
    for f in args.folds:make(args,f)
