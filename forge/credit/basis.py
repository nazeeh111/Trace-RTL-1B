"""A low-dimensional conditional price model over a fixed graph encoder.

Cluster the hidden node states on the fit partition only. For each implementation
collect the observed charge and predicted charge in *each* cluster. Learning can
then repeatedly see exact whole-graph area without rounding each gate into its
own area label. No clustering, alignment or profiling uses evaluation CPUs.
"""
from fit import *
from synthetic import Task
from representation import DIM
sys.path.append(str(ROOT/'backbone'))
from cache import unpack,REV,init_db,contexts,encode
from circuit import describe as tokens
from adapt import read as end_norm,norm
from torch import nn

@torch.no_grad()
def hidden(model,inputs):
    x,leaf,phase,crit,active,group=inputs
    h=F.silu(model.enc(x))
    for layer in model.steps:h=layer(h,leaf,phase,x)
    u=model.head(torch.cat([x,h],-1))[:,0]
    prices=F.softplus(u+.2-3*(1-x[:,12]))*active
    return torch.cat([x,h],1),prices

def distances(x,c):
    return (x@c.T*2-c.square().sum(-1)).argmax(1)

def cluster(sample,k,seed):
    gen=torch.Generator().manual_seed(seed)
    mu=sample.mean(0);sd=sample.std(0).clamp_min(.09)
    v=((sample-mu)/sd).clamp(-5,5)
    c=v[torch.randperm(len(v),generator=gen)[:k]]
    for i in range(16):
        ids=distances(v,c)
        size=torch.bincount(ids,minlength=k).unsqueeze(1)
        center=torch.zeros_like(c).index_add_(0,ids,v)/size.clamp_min(1)
        c=torch.where(size>0,center,c)
    return mu,sd,c

class Categories(nn.Module):
    def __init__(self,k,h):
        super().__init__()
        self.register_buffer('mean',torch.zeros(h))
        self.register_buffer('std',torch.zeros(h))
        self.register_buffer('centroids',torch.zeros(k,h))
    def forward(self,x):
        return distances(((x-self.mean)/self.std).clamp(-5,5),self.centroids)

def cache_graphs(args):
    torch.set_num_threads(1)
    start=time.process_time();wall=time.monotonic()
    scorer=Score(args.init)
    base,params=tensors(args.init)
    if base['physical'] or base['control']['stop']>args.stop:raise ValueError('unexpected pricing model')
    with sqlite3.connect(f'file:{args.context}?mode=ro',uri=True) as db:
        init_db_readonly=db.execute("select * from run").fetchone()
        fp=sha(b''.join((ROOT/'backbone'/p).read_bytes() for p in ['llama.py','circuit.py']))
        if init_db_readonly!=(0,REV,fp):raise ValueError('backbone mismatch')
        if db.execute('select max(seed) from records').fetchone()[0]<args.stop:raise ValueError('incomplete source contexts')
        catalog={d:(x,b) for d,x,b in db.execute('select digest,features,ctx from records where seed<?',(args.stop,)).fetchall()}
    with sqlite3.connect(f'file:{args.input}?mode=ro',uri=True) as db:
        if db.execute("select code from info").fetchone()!=(setup(),):raise ValueError('ledger mismatch')
        sql="""select seed,kind,split,id,n,m,a,s,bits,credit,file from graphs join roots using(seed)
               where seed<? order by seed,id"""
        records=db.execute(sql,(args.stop,)).fetchall()
        if records[-1][0]<args.stop-1:raise ValueError('partial database')
    roots={};groups=[];stats=Counter()
    devset=hashlib.sha256()
    for seed,kind,split,key,n,m,a,s,b,c,d in records:
        pk=sha(Task(seed).render(0).encode())
        if pk not in catalog:
            stats['unavailable']+=1
            continue
        if a<=0 or s is None or s>=2:
            stats['untimed']+=1
            continue
        if pk not in roots:
            roots[pk]=len(roots)
        raw=zlib.decompress(b)
        if sha(raw)!=key:raise ArithmeticError('digest')
        g=Graph.load(raw,n,m)
        if len(g.gates)<=g.n+1:continue
        fold=2 if split=='validation' else 1 if (seed//10)%7==0 else 0
        devset.update((key+pk+str(fold)).encode())
        stats[('fit','dev','mixed')[fold]]+=1
        groups.append((seed,fold,roots[pk],a,describe(g),torch.from_numpy(np.frombuffer(zlib.decompress(c),np.float32).copy()),key))
    vectors,ctx=zip(*(catalog[k] for k in roots))
    x,z,u=[torch.from_numpy(np.stack(y)) for y in ([np.frombuffer(v,np.float32) for v in vectors],
                                                   *zip(*[unpack(v) for v in ctx]))]
    print('contexts',len(roots),'graphs',len(groups),stats,'width',x.shape[1],flush=True)
    cache=[];sub=[]
    gen=torch.Generator().manual_seed(args.seed)
    for i in range(0,len(groups),48):
        part=groups[i:i+48]
        features=join([item[4] for item in part])
        state,charges=hidden(scorer.model,features)
        numer=torch.cat([item[5] for item in part])
        owners=features[-1]
        cache.append((state,charges,numer,owners))
        keep=torch.tensor([r[1] for r in part])[owners].eq(0)&(charges>0)
        fit=state[keep]
        if len(fit):
            sub.append(fit[torch.randperm(len(fit),generator=gen)[:1800]])
    sample=torch.cat(sub)
    del sub
    if len(sample)<args.bins:raise ValueError('insufficient nodes')
    mu,sd,centers=cluster(sample,args.bins,args.seed)
    print('fit cluster sample',len(sample),'cpu',round(time.process_time()-start,2),flush=True)
    raw=[];gold=[]
    for h,q,target,group in cache:
        ix=distances(((h-mu)/sd).clamp(-5,5),centers)+args.bins*group
        for dst,price in [(raw,q),(gold,target)]:
            dst.append(torch.bincount(ix,price,minlength=(int(group.max())+1)*args.bins).view(-1,args.bins))
    bins=torch.cat(raw)
    measured=torch.cat(gold)
    seed,fold,root,area=[torch.tensor([q[j] for q in groups]) for j in range(4)]
    if not torch.allclose(area,measured.sum(1),atol=.01,rtol=.0001):raise ArithmeticError('lost area')
    if (bins.sum(1)<=0).any():raise ArithmeticError('empty cost')
    meta=dict(encoder=sha(args.init.read_bytes()),backbone=REV,signature=devset.hexdigest(),seed=args.seed,
              bins=args.bins,stop=args.stop,dim=len(mu),x=x.size(1),graph_stats=dict(stats),roots=len(roots),
              rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              cpu=round(time.process_time()-start,3),wall=round(time.monotonic()-wall,3))
    args.out.mkdir(parents=True,exist_ok=True)
    store(args.out/'categories.safetensors',dict(mean=mu,std=sd,centroids=centers),meta)
    payload=dict(x=x,z=z,u=u,root=root,seed=seed,fold=fold,area=area,observed=measured,prior=bins,
                 end=end_norm(args.base),meta=meta)
    torch.save(payload,args.out/'cache.part')
    (args.out/'cache.part').replace(args.out/'cache.pt')
    print(json.dumps(meta),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('input','context','init','base','out'):p.add_argument(k,type=Path)
    p.add_argument('--stop',type=int,default=600)
    p.add_argument('--bins',type=int,default=64)
    p.add_argument('--seed',type=int,default=3171)
    cache_graphs(p.parse_args())
