"""Generate and check whole bit cells from a requested instruction set.

One proposal is a bounded program, including the number and fanout
of its controls. Legal syntax does not imply functional correctness.
All programming domains are recomputed exactly for every completion.
"""
from scribe import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as policy,Machine,STEPS,START,END,NT,META,
          BLOCK,PIN,WIRE,NODE,ARGS,alphabet,decode,outcome_set,stream,condition,open_net,time)
from language import FEES
from descend import fee,key_for,db_open,fetch,zlib
from trajectory import Domain,nearest
from mix import make,factors
from collections import defaultdict
from dataclasses import dataclass
import math


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def sample_inputs(targets,spec,rng,mode):
    n,m=targets.shape
    price=rng.choice([35,36,37,38,39,40,41,42],size=n,p=[.05,.05,.09,.12,.17,.18,.21,.13])
    pins=np.clip((price-26)//3+rng.integers(-1,3,size=n),3,8)
    latency=rng.choice([2,3],size=n,p=[.9,.1])
    z=condition(torch.from_numpy(targets),torch.from_numpy(price),torch.from_numpy(pins),
                torch.from_numpy(latency))
    if spec['mode']=='price' or mode=='blind':z[:,:-3]=0
    elif spec['mode']=='unconditional':z*=0
    elif mode=='flip':z[:,:-3]=z[:,np.roll(np.arange(m),m//2)]
    elif mode!='normal':raise ValueError('unknown condition')
    return z,price


def restrict(p,state,ceiling):
    gate=(state[:,3]+state[:,5])<CELLS
    ok=np.broadcast_to(np.arange(NT)<BLOCK,p.shape).copy()
    more=ceiling-state[:,6]
    ok[:,BLOCK:PIN]=gate[:,None]&(np.repeat(FEES,2)[None,:]<=more[:,None])
    ok[:,PIN]=state[:,4]<PIN_LIMIT
    ok[:,WIRE:NODE]=np.arange(2*PIN_LIMIT)[None,:]<2*state[:,4,None]
    ok[:,NODE:START]=np.arange(2*CELLS)[None,:]<2*state[:,5,None]
    p[~ok]=-np.inf


@torch.inference_mode()
def draw(net,spec,target,rng,mode='normal',ceiling=46,temperature=.86):
    n=len(target)
    intent,price=sample_inputs(target,spec,rng,mode)
    machines=[Machine() for _ in range(n)]
    prefix=torch.full((n,1),START,dtype=torch.long)
    hidden=None
    mass=np.zeros(n,np.float64)
    for i in range(STEPS):
        ctx=np.array([m.context() for m in machines],np.int32)
        z,_,hidden=net(prefix,torch.from_numpy(ctx[:,None,:]),intent,hidden)
        p=z[:,0,:].numpy()/temperature
        restrict(p,ctx,ceiling)
        # A fixed independent Gumbel vector at each machine and time.
        # No resampling of dead ends or rejected outputs.
        t=np.argmax(p+rng.gumbel(size=p.shape),axis=1)
        live=ctx[:,0]<2
        mass[live]+=(p[np.arange(n),t]-np.logaddexp.reduce(p,axis=1))[live]
        for j in np.flatnonzero(live):machines[j].step(int(t[j]))
        if all(m.ready for m in machines):break
        prefix=torch.from_numpy(t[:,None])
    require(all(m.ready and m.spent<=ceiling for m in machines),'generation overflow')
    return [pack(m.finish()) for m in machines],mass


@dataclass
class Corpus:
    syntax:set
    outcomes:set
    costs:object
    feasible:object
    table:object

    @classmethod
    def make(cls,corpus,scope,rules,meta):
        require(sha(corpus.read_bytes())==meta['corpus'],'corpus mismatch')
        with np.load(corpus,allow_pickle=False) as f:
            x=f['x']
            groups=f['family']
            cost=f['fee']
            z=f['z']
        take=np.flatnonzero(groups[:,0]>=26)
        size=meta['config']['limit']
        if size:take=take[np.random.default_rng(2718).permutation(len(take))[:size]]
        if scope=='all':take=np.arange(len(x))
        elif scope!='fit':raise ValueError('unknown bank')
        code_set={bytes(a[a!=END]) for a in x[take]}
        family={bytes(b) for b in groups[take]}
        if tuple(map(tuple,meta['modes']))==tuple(rules.modes):
            flags=(z.astype(np.uint64)<<np.arange(z.shape[1],dtype=np.uint64)).sum(axis=1)
        else:
            labels=rules.evaluate([pack(decode(bytes(a[a!=END]))) for a in x])
            flags=labels.masks[:,0]
        return cls(code_set,family,fee(cost)[take],flags[take],x[take])

    def floor(self,mask):
        ok=self.feasible&mask==mask
        return int(self.costs[ok].min()) if ok.any() else None


def goal(v,profile):
    want=set(map(challenge,v))
    return np.array([int(tuple(x) in want) for x in profile],np.float32)



def generation(src,rules,corpus,actor,meta,a,rng):
    row,v,start=src
    query=goal(v,meta['modes'])
    target=rules.target(v)
    low=corpus.floor(target)
    z=np.repeat(query[None,:],a.n,axis=0)
    h=cpu()
    keys,scores=draw(actor,meta['config'],z,rng,a.mode,a.ceiling,a.temperature)
    inference=cpu()-h
    hs=sha(raw([k.hex() for k in keys]))
    unique={}
    for i,k in enumerate(keys):unique.setdefault(k,i)
    b=rules.evaluate(list(unique))
    m=b.masks[:,0]
    ok=m&target==target
    weak=b.masks[:,1]&target==target
    charge=fee(b.meta)
    index=sorted(np.flatnonzero(ok).tolist(),key=lambda i:(charge[i],-scores[unique[key_for(b.acts[i])]]))
    valid=set()
    distinct=set()
    offers=[]
    for i in index:
        key=key_for(b.acts[i])
        term=stream(unpack(key))[0]
        family=bytes.fromhex(sha(outcome_set(key)))
        fresh=family not in corpus.outcomes
        require(not fresh or term not in corpus.syntax,'inconsistent novelty')
        detail=dict(key=key.hex(),index=unique[key],price=int(charge[i]),
               program=sha(term),seen=term in corpus.syntax,family=family.hex(),new=fresh)
        if len(offers)<a.keep or (fresh and not any(o['new'] for o in offers)):offers.append(detail)
        valid.add(term)
        if fresh:distinct.add(family)
    checks={}
    chosen=offers[:1]+[o for o in offers if o['new']][:1]
    for t in chosen:
        key=bytes.fromhex(t['key'])
        dom=Domain.make(v,key)
        _,assign=nearest(dom.initial.solved())
        Instantiated.checked(v,unpack(key),assign)
        n=len(factors(unpack(key)))
        g=make(key,v,assign,row['width'],n if n else None,1,'2')
        checks[sha(g.binary())]=g
    high=validate(v,row['width'],checks)
    return dict(origin=row['digest'],target=int(target),asked=int(query.sum()),missing=len(set(map(challenge,v)))-int(query.sum()),
             bank=low,hash=hs,emitted=a.n,unique=len(b),valid=int(ok.sum()),near=int(weak.sum()),novel=len(distinct),
             designs=len(valid),early=bool(ok[0]),best=offers[0]['price'] if offers else None,
             new_price=min([x['price'] for x in offers if x['new']],default=None),
             offers=offers,graphs=sorted(checks),nodes=high,inference=inference,cpu=cpu()-h)


def summarize(d,r):
    best=r['best']
    low=r['bank']
    d.update(parents=1,emitted=r['emitted'],unique=r['unique'],valid=r['valid'],near=r['near'],
         novel=r['novel'],solved=int(best is not None),first=int(r['early']),checks=len(r['graphs']),
         new_program=int(bool(r['novel'])),cpu=r['cpu'],inference=r['inference'])
    if low is None:
        d.update(uncovered=1,found=int(best is not None))
    elif best is not None:
        d.update(pairs=1,better=int(best<low),equal=int(best==low),points=(low-best)/1024.,
                 strict=int(best//1024<low//1024))


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,trained=open_net(a.model)
    meta=trained['info']['recipe']
    require(0<a.n<=8192 and 1<=a.keep<=64 and a.temperature>0,'parameters')
    data=training(a.src,a.book,a.end)
    modes={challenge(t) for _,v,_ in data for t in v}
    rules=Spectrum.make(sorted(set(map(tuple,meta['modes']))|modes))
    corpus=Corpus.make(a.corpus,a.scope,rules,meta)
    cfg=dict(code=code(),weights=sha(a.model.read_bytes()),corpus=meta['corpus'],modes=rules.modes,
             sample=a.n,keep=a.keep,mode=a.mode,temperature=a.temperature,seed=a.seed,scope=a.scope,
             ceiling=a.ceiling,book=sha(raw(read(a.book))))
    db=db_open(a.out,cfg)
    print('configuration',sha(raw(cfg)),len(corpus.syntax),len(corpus.outcomes),flush=True)
    d=Counter()
    for j in range(a.start,a.end):
        src=data[j]
        key=src[0]['digest'],'train',j
        r=fetch(db,key)
        if r is None:
            rng=np.random.default_rng(a.seed+int(key[0][:8],16))
            r=generation(src,rules,corpus,actor,meta,a,rng)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(r))))
        require(r['origin']==key[0] and r['target']==rules.target(src[1]),'resume')
        summarize(d,r)
        if d['parents']<=2 or d['parents']%8==0:print(j,dict(d),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(d))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','corpus','model','out'):p.add_argument(k,type=Path)
    for k,v in dict(n=1024,start=320,end=352,keep=8,seed=1717,temperature=.86,ceiling=46).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--scope',choices=['all','fit'],default='all')
    p.add_argument('--mode',choices=['normal','blind','flip'],default='normal')
    main(p.parse_args())

