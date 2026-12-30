"""Build the same whole instruction map with different internal programs.

Choose all actions before any implementation. A mode has an exact
domain of control assignments. Neighbor preference is a proposal only.
Check every endpoint as an independent word against the original tables.
"""
from boundary import (Path,Program,Instantiated,Scan,assignments,challenge,branch,read,restore,
        validate,pack,unpack,key_for,require,sha,raw,cpu,np,training,json,argparse,Counter,
        lru_cache,time,torch,outcome,stamp,dataclass,code as scan,factors,tree,gzip)
from descend import Spectrum,fee,db_open,fetch,zlib,resource
from catalog import code as inventor,load_seeds
from types import SimpleNamespace
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+(scan()+inventor()).encode())


def programs(path,book,src):
    v=json.loads(gzip.decompress(path.read_bytes()))
    meta=v['meta']
    require(meta['engine']==inventor(),'library engine mismatch')
    rules,targets,keys,roots=load_seeds(SimpleNamespace(book=book,src=src,n=meta['parents']))
    require(sha(raw([k.hex() for k in keys]))==meta['forms'] and sha(targets.tobytes())==meta['targets'],
            'wrong library origins')
    return rules,keys,sorted(set(keys).union(bytes.fromhex(k) for k in v['bank']))


def codes(x,v,options):
    return tuple(tuple(word+(branch(t,k)[0]<<x.pins) for word,k in options[t]) for t in v)


def bind(x,v,variant,rng):
    options=assignments(x,v)
    if variant=='first':return tuple(options[t][0] for t in v)
    n=len(v)
    order=range((n-1).bit_length())
    require(n==1<<len(order),'input width')
    bias=codes(x,v,options)
    indices=list(range(n))
    # Equal pin patterns on adjacent opcodes can remove control inputs
    # from a column. Also allow two synonyms to be realized differently.
    picks=[0 if variant=='local' else int(rng.integers(len(options[t]))) for t in v]
    curr=[row[k] for row,k in zip(bias,picks,strict=True)]
    if variant=='noise':return tuple(options[t][p] for t,p in zip(v,picks,strict=True))
    for it in range(4):
        rng.shuffle(indices)
        delta=0
        for j in indices:
            if len(bias[j])==1:continue
            adjacent=[curr[j^(1<<k)] for k in order]
            q=[sum((u^w).bit_count() for u in adjacent) for w in bias[j]]
            at=min(range(len(q)),key=lambda i:(q[i],i!=picks[j],i))
            delta+=int(at!=picks[j])
            curr[j]=bias[j][at]
            picks[j]=at
        if not delta:break
    return tuple(options[t][p] for t,p in zip(v,picks,strict=True))


@dataclass
class Inventory:
    rules:object
    seed:object
    bank:object
    chains:object

    @classmethod
    def create(cls,a):
        rules,pre,keys=programs(a.bank,a.book,a.src)
        chosen=rules.evaluate(keys)
        eligible={j for j,k in enumerate(keys) if factors(unpack(k))}
        valid=chosen.take(np.array(sorted(eligible),int))
        return cls(rules,rules.evaluate(pre),chosen,valid)

    def rank(self,values,seed=False):
        req=self.rules.target(values)
        x=self.seed if seed else self.chains
        fit=np.flatnonzero(x.masks[:,0]&req==req)
        indices=fit[np.argsort(fee(x.meta[fit]),kind='stable')]
        return [key_for(x.acts[j]) for j in indices]


def selected(row,v,original,bank,rng):
    best=bank.rank(v)
    pre=bank.rank(v,True)
    origins=[('current',original[0])]
    if pre:origins.append(('reuse',pre[0]))
    if best:
        origins.append(('open',best[0]))
        choices=[k for k in best if k not in original and k!=best[0]]
        if choices:
            origins.append(('other',choices[int(rng.integers(min(12,len(choices))))]))
    return origins


def axes(n,a):
    if not n:return [(None,0,'linear'),(None,0,'bk')]
    middle=max(0,n-1)
    alternate=(0,1,1,0)
    def phase(m):return [middle if alternate[i%4] else n for i in range(m)]
    if a=='dense':
        return [(n,1,'linear')]+[(z,k,t) for t in ('2','3','bk') for z in (n,middle,phase) for k in (1,2)]
    if a=='simple':return [(n,1,'linear'),(n,1,'2'),(middle,1,'2'),(n,2,'2'),(middle,2,'2')]
    raise ValueError('grid')


def make(key,values,settings,w,phase,enc,layout):
    p=unpack(key)
    machine=Instantiated.checked(values,p,settings)
    if phase is None:return machine.graph(w,tree(w-1,layout))
    return Scan(machine,phase,enc).graph(w,layout)


def trial(a,src,bank):
    row,v,initial=src
    w=row['width']
    rng=np.random.default_rng(a.seed+int(row['digest'][:8],16))
    h=cpu()
    proposals=selected(row,v,initial,bank,rng)
    graphs={}
    setups={}
    log=[]
    show={}
    for label,key in proposals:
        p=unpack(key)
        chain=factors(p)
        num=len(chain)
        if not num and label not in ('current','open'):continue
        # For the phase intervention keep assignments identical between
        # variants of the same starting program.
        if key not in setups:selections=setups[key]=bind(p,v,a.assign,rng)
        else:selections=setups[key]
        show[label]=dict(program=key.hex(),assignment=selections,cost=p.cost,chain=num)
        for phase,enc,layout in axes(num,a.grid):
            if callable(phase):phase=phase(w-1)
            g=make(key,v,selections,w,phase,enc,layout)
            k=sha(g.binary())
            graphs[k]=g
            log.append(dict(label=label,phase=phase,encoding=enc,layout=layout,graph=k,score=g.score()))
    build=cpu()-h
    t=cpu()
    proof=validate(v,w,graphs)
    verify=cpu()-t
    start=cpu()
    measured=outcome(graphs) if a.map else {}
    return dict(digest=row['digest'],width=w,log=log,sets=show,metrics=measured,
                build=build,nodes=proof,verify=verify,map_cpu=cpu()-start,cpu=cpu()-h)


def summary(d,r):
    m=r['metrics']
    d.update(n=1,mapped=len(m),proposals=len(r['log']),cpu=r['cpu'],proof=r['verify'])
    if not m:return
    a={}
    for q in r['log']:
        x=m[q['graph']]
        if x.get('slack',-1)<0:continue
        key=q['label']
        def put(t):a[t]=min(a.get(t,1e7),x['area'])
        put(key)
        if q['phase']==r['sets'][key]['chain']:put('phase0')
        else:put('phase1')
        if key=='current' and q['phase']==r['sets'][key]['chain']:put('start')
    d.update(feasible=int(bool(a)),error=sum('error' in v for v in m.values()))
    if not a:return
    if 'phase0' in a:
        diff=1-min(a.values())/a['phase0']
        d.update(paired=1,shifted=int(diff>0),phase_points=100*diff)
    if 'current' in a:
        diff=1-min(a.values())/a['current']
        d.update(base=1,win=int(diff>0),points=100*diff)


def run(a):
    torch.set_num_threads(1)
    bank=Inventory.create(a)
    data=training(a.src,a.book,a.n)
    cfg=dict(code=code(),data=sha(raw(read(a.book))),bank=sha(a.bank.read_bytes()),target=a.grid,
        assignments=a.assign,seed=a.seed,mapping=stamp() if a.map else None)
    print('inventory',len(bank.seed),len(bank.bank),len(bank.chains),sha(raw(cfg)),flush=True)
    db=db_open(a.out,cfg)
    d=Counter()
    for j in range(a.start,a.n,a.step):
        src=data[j]
        key=(src[0]['digest'],'train',j)
        r=fetch(db,key)
        if r is None:
            r=trial(a,src,bank)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(r),5)))
        require(r['digest']==src[0]['digest'] and r['sets']['current']['program']==src[2][0].hex(),
                'wrong primary cell')
        summary(d,r)
        if d['n']<=2 or d['n']%8==0:print(j,dict(d),flush=True)
    print('done',dict(d),resource.getrusage(0).ru_maxrss)


def options():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','bank','out'):p.add_argument(k,type=Path)
    p.add_argument('--grid',choices=['simple','dense'],default='simple')
    p.add_argument('--assign',choices=['first','noise','local','random'],default='local')
    p.add_argument('--map',action='store_true')
    for k,v in dict(n=48,start=0,step=1,seed=26017).items():p.add_argument('--'+k,type=int,default=v)
    return p


if __name__=='__main__':run(options().parse_args())

