"""Translate learned spatial gradients into a heterogeneous circuit.

Measure every homogeneous donor once. Each gate belongs to the largest
operand bit in its support, even for a reduction or a flag. Control-only
logic contributes an entry charge. Exact path adjoints, not observed times,
credit each bit for its contribution to predicted delay. The discrete
dynamic program prices the resulting links, then rebuilds its proposals.
"""
from mosaic import (Path,raw,sha,require,Graph,torch,dataclass,library,read,restore,cpu,
     algebra,base,arm,Task,Relation,reference,Counter,np,random,Bypass,Control,ports,
     argparse,Generator,Mosaic,battery,connector,invariant,bridge,code as linking)
from allocate import Agent,proposals,Field,normalize,rebuild,fingerprint
from cutschedule import analytic,score,load
from itertools import product
import math


def code():return sha(Path(__file__).read_bytes()+linking().encode())


def owner(g,w):
    m=g.n-2*w
    require(0<m<=12,'input layout')
    which=[0]*(1+m)+list(range(1,w+1))*2
    for l,r in g.gates[g.n+1:]:
        which.append(max(which[l>>1],which[r>>1]))
    return np.asarray(which,dtype=np.int32)


def prices(model,graphs,w,slot='rtl'):
    if model:
        estimates,a,d,adj,v=score(model,graphs,slot,True)
        area=a.numpy().astype(np.float64)
        critical=(d*adj).numpy().astype(np.float64)
    else:
        estimates=[]
        area=[]
        critical=[]
        for g in graphs:
            field=analytic(g,list(range(len(g.gates))),slot)
            estimates.append([field.gain*.62,field.arrival*.046+.15])
            critical.extend(field.taps*.046)
            area.extend(np.where(np.arange(len(g.gates))>g.n,.62,0.))
    q=0
    rows=[]
    for i,g in enumerate(graphs):
        stop=q+len(g.gates)
        ids=owner(g,w)
        a=np.bincount(ids,weights=area[q:stop],minlength=w+1)
        c=np.bincount(ids,weights=critical[q:stop],minlength=w+1)
        require(abs(a.sum()-estimates[i][0])<.001*max(1.,a.sum()),'inconsistent gate prices')
        rows.append([a,c])
        q=stop
    require(q==len(area)==len(critical),'misaligned rows')
    return np.asarray(rows),np.asarray(estimates)


def transition(values,bank):
    m=(len(values)-1).bit_length()
    k=len(bank)
    fees=np.zeros((k,k))
    levels=np.zeros_like(fees)
    links={}
    for a,b in product(range(k),repeat=2):
        if a==b:continue
        table=connector(values,bank[a],bank[b])
        g=Graph(m+1)
        ctrl=Control(g,[i*2 for i in range(1,m+1)])
        g.out=[bridge(ctrl,table,2*(m+1))]
        fees[a,b],levels[a,b]=g.prune().score()
        links[a,b]=table
    return fees,levels,links


def optimum(unary,begin,cross,max_steps=2):
    """Every path of length w and exactly h axial changes is represented."""
    k,w=unary.shape
    require(begin.shape==(k,) and cross.shape==(k,k) and w>=1,'price shape')
    # Dynamic state is end cell, number of changes. Keep lexicographic
    # witnesses in ties for deterministic reconstruction.
    prev={(i,0):(begin[i]+unary[i,0],(i,)) for i in range(k)}
    for t in range(1,w):
        state={}
        for (i,h),(s,p) in prev.items():
            for j in range(k):
                step=h+(i!=j)
                if step>max_steps:continue
                row=(s+cross[i,j]+unary[j,t],p+(j,))
                if (j,step) not in state or row<state[j,step]:state[j,step]=row
        prev=state
    return [min(v for (i,q),v in prev.items() if q==step)
            for step in range(min(w,max_steps+1) if k>1 else 1)]


def objective(signals,links,beta,strength):
    area,delay=signals[:,0,:],signals[:,1,:]
    shared=(area[:,0]+beta*delay[:,0])
    unary=area[:,1:]+beta*delay[:,1:]
    # The first control cone is paid once. A re-entry can share the
    # earlier controls, so this surcharge is only a heuristic.
    price=links[0]*.62+links[1]*beta*.02
    cross=(price+shared[None,:]*strength)*(1.-np.eye(len(area)))
    return unary,shared,cross


def verify_dp():
    rng=np.random.default_rng(8406)
    t=0
    for k,w in product(range(1,5),range(2,7)):
        for _ in range(8):
            unary=rng.integers(0,6,(k,w))
            start=rng.integers(0,4,k)
            join=rng.integers(0,3,(k,k))
            np.fill_diagonal(join,0)
            best={}
            for p in product(range(k),repeat=w):
                steps=sum(i!=j for i,j in zip(p,p[1:]))
                if steps>3:continue
                q=start[p[0]]+sum(unary[i,j] for j,i in enumerate(p))+sum(join[i,j] for i,j in zip(p,p[1:]))
                best[steps]=min((q,p),best.get(steps,(math.inf,())))
            answer=optimum(unary,start,join,3)
            require(answer==[best[j] for j in range(len(best))],'dynamic plan')
            t+=len(answer)
    print('exhaustive',t,flush=True)


def single_core(values,bank,plan):
    # Emit the original construction in the no-switch case. Homogeneous
    # reference topologies can include their own specialized mux rules.
    if len(set(plan))==1:return bank[plan[0]]
    return Mosaic(values,bank,plan)


def candidates(values,bank,w,model,slot='rtl',shuffle=0):
    """Emit 18 programs with no implementation feedback at inference.

    Twelve segment solutions optimize for area or a mixture of area and
    time. Six more cross learned segment boundaries with a nonuniform
    prefix budget. Geometry is fixed prior to rebuilding those graphs.
    """
    links=transition(values,bank)
    offers=[]
    details=[]
    identities=[]
    named=('linear','bk')
    forests=[[b.graph(w,base(w-1,a)) for b in bank] for a in named]
    measured,totals=prices(model,sum(forests,[]),w,slot)
    k=len(bank)
    for r,name in enumerate(named):
        cells=measured[k*r:k*(r+1)].copy()
        if shuffle:
            # Preserve cell totals and instruction logic, destroy location.
            m=np.random.default_rng(shuffle).permutation(w)
            cells[:,:,1:]=cells[:,:,1:][:,:,m]
        include=[]
        ideals=totals[k*r:k*(r+1),:]
        penalty=ideals[:,0].mean()/max(.02,ideals[:,1].mean())
        for strength in (0.,.65):
            objective_data=objective(cells,links,strength*penalty,.14)
            for count,(score_,path) in enumerate(optimum(*objective_data)):
                offers.append((path,base(w-1,name),dict(proxy=float(score_),regime=strength,changes=count)))
                if r==0 and count:include.append(path)
        if r:continue
        # A spatially aligned estimate of the pressure cost at each
        # transition, reconstructed from the competing ripple trajectories.
        for i,plan in enumerate(include[:3]):
            cols=cells[np.asarray(plan),:,1+np.arange(w)]
            stress=cols[:,1].copy()
            scale=max(1.e-8,stress.mean())
            taps=np.clip(stress/(3*scale),0,1)
            charge=cols[:,0]
            field=Field(float(charge.sum()),float(stress.sum()),taps,charge,stress)
            choices=proposals(field,limit=4)
            for tree,data in choices[1:3]:
                offers.append((plan,tree,dict(changes=1+int(i==1),adaptive=True,**data)))
    meta=dict(prices=sha(raw(measured.tolist())),estimates=totals.tolist(),queries=len(totals))
    return offers,meta


def pure(bank,w,budget):
    # Credit the competitor with the entire probe allowance. It can
    # use those slots for additional complete circuits under the ranker.
    result=[]
    trees=[base(w-1,k) for k in ('bk','linear','sk','ks')]
    trees.extend(Bypass(tuple(step if i%step==0 else 1 for i in range(1,w)))
                 for step in (2,3,4,5,6,7))
    for tree in trees:
        for i in range(len(bank)):
            result.append(((i,)*w,tree,dict(changes=0)))
    return result[:budget+2*len(bank)]


def sign(b):
    return sha(raw([b.cols,b.witness,b.initial,b.gate,b.enable,b.terminal,
        getattr(b,'encoding',0),b.decoder.state() if hasattr(b,'decoder') else None]))


@dataclass
class Trial:
    values:tuple
    cells:dict
    w:int
    kind:str='rtl'
    budget:int=18

    def predict(self,source,critic,*,shuffle=0,render=None,force=False,uniform=False,
                limit=3,unique=True):
        start=cpu()
        bank=tuple(self.cells.values())
        names=list(self.cells)
        if render is None:render=lambda b,t:b.graph(self.w,t)
        if uniform:
            plans=pure(bank,self.w,self.budget)
            context=dict(queries=0)
        else:
            plans,context=candidates(self.values,bank,self.w,source,self.kind,shuffle)
        require(plans and len(plans)+context['queries']<=self.budget+2*len(bank),'construction budget')
        pool={}
        records=[]
        for path,tree,stat in plans:
            if force and len(set(path))==1:continue
            b=single_core(self.values,bank,path)
            g=render(b,tree)
            h=sha(g.binary())
            if h not in pool:
                pool[h]=g
                records.append(dict(program=[names[j] for j in path],tree=normalize(tree),
                   details=stat,graph=h,score=g.score()))
        require(records,'empty offer')
        prices_=Agent(source,critic,slot=self.kind).forecasts(list(pool.values()))
        taken=[]
        for i in np.argsort(prices_[:,0],kind='stable'):
            rec=records[i]
            if unique and any(rec['program']==y['program'] for y in taken):continue
            taken.append(rec)
            if len(taken)==limit:break
        for i,r in enumerate(records):r['prediction']=prices_[i].tolist()
        if len(taken)<limit:
            for i in np.argsort(prices_[:,0],kind='stable'):
                if records[i] not in taken:taken.append(records[i])
                if len(taken)==limit:break
        info=dict(context,count=len(plans),screened=len(records),seal=sha(raw(records)),
                  cpu=cpu()-start,splices=sum(len(set(r['program']))>1 for r in records))
        return [(pool[r['graph']],r) for r in taken],info

    def restore(self,item,render=None):
        b=single_core(self.values,tuple(self.cells.values()),tuple(
            list(self.cells).index(s) for s in item['program']))
        tree=rebuild(self.w,item['tree'])
        if render is None:render=lambda b,t:b.graph(self.w,t)
        g=render(b,tree)
        require(sha(g.binary())==item['graph'],'invalid construction')
        return g


def tests(a):
    verify_dp()
    torch.set_num_threads(1)
    model=load(a.model)[0]
    readout=Generator(a.readout) if a.readout else None
    lib=library()
    data=read(a.book)
    stats=Counter()
    t=cpu()
    for i in range(a.start,a.end):
        r=data['parts']['train'][i]
        w=r['width']
        values=restore(r)
        bank=battery(values,w,arm(r),lib,readout)
        signatures={k:sign(b) for k,b in bank.items()}
        tool=Trial(values,bank,w)
        u,y=reference(values,w)
        for m,c in ((model,model),(None,None),(None,model),(model,None)):
            options,total=tool.predict(m,c)
            stats.update(screened=total['screened'],queries=total['queries'])
            for g,rec in options:
                tool.restore(rec)
                require(u.load(g)==y,'mismatch')
                stats.update(accepted=1,mixed=len(set(rec['program']))>1,jump='jump' in rec['tree'])
        stats.update(parents=1)
        print(i,dict(stats),round(cpu()-t,4),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--readout',type=Path)
    for k,v in dict(start=2236,end=2244).items():p.add_argument('--'+k,type=int,default=v)
    tests(p.parse_args())
