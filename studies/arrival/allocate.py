"""Synthesize nonuniform carry circuits from a learned time derivative.

A run leaves its internal states available to output logic but rewires the
carry at its end. For each budget of additional unanchored nodes solve a
weighted segmentation problem. The adjoint at a run's exit limits how much
of the bypassed delay can matter, since many paths terminate within a run.
The proposed circuit is rebuilt from scratch before another prediction.
"""
from cutschedule import (Path,sha,raw,torch,require,Graph,load,np,random,math,
    score,Circuit,HEADS,features,pack,cpu,Counter,time,argparse,code as profiling,
    lab,restore,read,library,algebra,base,reference,arm,Task,Relation,
    dataclass,Bypass,record,Field,assess,directions)
from functools import lru_cache
from itertools import product
from time import monotonic


def code():return sha(Path(__file__).read_bytes()+profiling().encode())


def potential(field,price=.08,limit=7,permute=None):
    n=len(field.bill)-1
    # A derivative can be near zero for all early bits. Retain a floor
    # to avoid assigning the entire budget to an identical small region.
    h=field.taps[1:].copy()
    delta=field.local[1:].copy()
    bill=field.bill[1:].copy()
    if permute is not None:
        order=np.random.default_rng(permute).permutation(n)
        h,delta,bill=h[order],delta[order],bill[order]
    avg=max(1.e-6,float(delta.mean()))
    delta/=avg
    bill/=max(1.e-6,float(bill.mean()))
    latest={(i,i+1):0. for i in range(n)}
    for start in range(n):
        for end in range(start+2,min(n,start+limit)+1):
            span=end-start
            downstream=h[end-1]
            saved=sum((.10+min(downstream,h[i]))*delta[i] for i in range(start,end-1))
            # The parallel segment has its own input trajectory. It can
            # arrive after the carry, especially near the least significant bit.
            load=max(0.,math.ceil(math.log2(span))+.65-start)
            excess=sum(bill[start:end-1])+.12*(span-2)**2
            latest[start,end]=float(saved-load*(.10+downstream)-price*excess)
    return latest


def optimize(n,values):
    # dp[j][b] stores an exact optimum and a witness over states 1..j
    # with b auxiliary composition vertices. Each additional skip of r
    # bits needs r-1 of them. Distinct runs do not share such vertices.
    dp=[{} for _ in range(n+1)]
    dp[0][0]=(0.,())
    for j in range(1,n+1):
        step=dp[j]
        for i in range(j-1,-1,-1):
            if (i,j) not in values:continue
            size=j-i-1
            for k,(old,parts) in dp[i].items():
                q=old+values[i,j]
                cost=k+size
                if cost in step and step[cost][0]>=q:continue
                step[cost]=(q,parts+(1,)*size+(size+1,))
    return dp[n]


def proposals(field,permutation=None,limit=12,peak=7):
    n=len(field.taps)-1
    require(2<=limit<=128 and 2<=peak<=12,'budget')
    values=potential(field,limit=peak,permute=permutation)
    table=optimize(n,values)
    reserve=min(len(table)-1,limit)
    emitted=[]
    if reserve:
        # Spread the first probes across the entire cost frontier.
        for size in sorted(set(np.linspace(1,len(table)-1,reserve).round().astype(int))):
            merit,seq=table[int(size)]
            emitted.append((Bypass(seq),dict(nodes=int(size),recovered=merit)))
    return emitted


def catalogue(n):
    return [base(n,k) for k in ('linear','bk','sk')]


def schedule(tree):
    return sorted([[a,b,r[0]] for (a,b),(l,r) in tree.graph().items()])


def fingerprint(tree):
    return sha(raw(schedule(tree)))


def normalize(tree):
    if isinstance(tree,Bypass):return dict(jump=tree.jump,shape=tree.shape)
    return dict(mode=next(k for k in ('linear','bk','sk','ks') if tree==base(tree.n,k)))


def rebuild(w,c):
    h=base(w-1,c['mode']) if 'mode' in c else Bypass(tuple(c['jump']),c['shape'])
    require(h.n==w-1 and raw(c)==raw(normalize(h)),'changed prefix')
    h.graph()
    return h


@dataclass
class Agent:
    # Source drives generation, critic evaluates the resulting graphs.
    source:object
    critic:object
    slot:str='rtl'
    variant:str='learn'
    scramble:int=None
    margin:float=.16

    def generate(self,block,w,count):
        n=w-1
        anchor=base(n,'linear')
        g,t=record(block,w,anchor)
        field=assess(self.source,[(g,t)],self.slot)[0]
        if self.variant=='random':
            rng=np.random.default_rng(89911)
            field=Field(0.,0.,rng.random(w),rng.random(w),rng.random(w))
        table=proposals(field,self.scramble,limit=count-3)
        entries=[(x,dict(fixed=True)) for x in catalogue(n)]+table
        return entries,field

    def forecasts(self,graphs):
        # The same program is explored in both learned and fixed
        # environments. These are forecasts, never admissibility tests.
        n=len(graphs)
        if self.critic is not None:
            v=pack([features(g) for g in graphs])
            with torch.no_grad():z=self.critic(v).numpy()
            require(np.isfinite(z).all(),'nonfinite price')
            a=z[:,1,0]
            t=z[:,1,1]
            if self.slot=='proxy':a,t=z[:,0,0],z[:,0,1]
            if self.slot=='placed':
                a=z[:,3,0]
                t=np.maximum(t,z[:,3,1])
        else:
            size=np.asarray([g.score()[0] for g in graphs])
            levels=np.asarray([g.score()[1] for g in graphs])
            a=size*.62
            t=levels*.046+.15
        # Estimate the constraint conservatively for *generation*. The
        # verifier later uses exactly 2 ns regardless of this soft penalty.
        if self.variant=='size':
            penalty=np.zeros(n)
        else:
            penalty=np.maximum(0,t-(2.-self.margin))**1.2
        return np.stack([a*(1.+penalty),a,t],1)

    def submit(self,block,w,budget,top,render=None):
        start=cpu()
        options,field=self.generate(block,w,budget)
        if render is None:render=lambda b,t:b.graph(w,t)
        graphs=[render(block,t) for t,r in options]
        metric=self.forecasts(graphs)
        used=set()
        order=[]
        for i in np.argsort(metric[:,0],kind='stable'):
            h=sha(graphs[i].binary())
            if h in used:continue
            used.add(h)
            tree,note=options[i]
            rec=dict(note,hardware=metric[i].tolist(),graph=h,program=normalize(tree),seal=fingerprint(tree))
            order.append((graphs[i],rec))
            if len(order)==top:break
        return order,dict(probes=1+len(options),adjoint=sha(raw(field.density().tolist())),cpu=cpu()-start,
              anchor=[field.gain,field.arrival])


def brute(values,n):
    best={}
    def visit(i,path,v):
        if i==n:
            b=n-len(path)
            best[b]=max(best.get(b,-1.e20),v)
            return
        for k in range(i+1,n+1):
            if (i,k) in values:visit(k,path+[k],v+values[i,k])
    visit(0,[],0.)
    return best


def test(a):
    rng=np.random.default_rng(6246)
    z=Counter()
    for i in range(a.count):
        n=int(rng.integers(3,14))
        field=Field(1.,1.,rng.random(n+1),rng.random(n+1),rng.random(n+1))
        values=potential(field,limit=int(rng.integers(2,10)))
        expected=brute(values,n)
        dp=optimize(n,values)
        require(set(expected)==set(dp),'missing budget')
        for charge,(value,seq) in dp.items():
            require(abs(value-expected[charge])<1.e-8,'not optimal')
            for k in range(4):
                net=Bypass(seq,k)
                require(len(net.graph())==n+charge and
                      normalize(rebuild(n+1,normalize(net)))==normalize(net),'invalid cost')
                z['networks']+=1
        z.update(parents=1,optima=len(dp))
    print(dict(z))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',default=160,type=int)
    test(p.parse_args())
