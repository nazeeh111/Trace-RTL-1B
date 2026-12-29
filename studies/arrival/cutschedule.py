"""Pressure on carry edges, extracted from a complete word graph.

Partition a carry path into variable length runs. Inside a run the
intermediate states stay visible to their readouts; its final state
can bypass any number of them. The bypass simultaneously creates
and removes gates. Neither the observations nor a timing analyzer
are consulted while writing a network.
"""
from timing_net import (Path,sha,raw,torch,require,Graph,load,np,random,math,
    score,Circuit,HEADS,features,pack,cpu,Counter,time,argparse,code as prediction)
from join_costs import (lab,restore,read,library,algebra,base,reference,arm,Task,Relation)
from experiments import ports
from matrix import Control,carries
from dataclasses import dataclass
from itertools import accumulate


def code():return sha(Path(__file__).read_bytes()+prediction().encode())


@dataclass(frozen=True)
class Bypass:
    jump:tuple
    shape:int=0

    @property
    def n(self):return len(self.jump)

    def graph(self):
        n=self.n
        parts={}
        def make(i,j):
            if i==j or (i,j) in parts:return
            if i==0:
                k=j-self.jump[j-1]
            elif self.shape==0:k=(i+j)//2
            elif self.shape==1:k=j-1
            elif self.shape==2:k=i
            elif self.shape==3:k=j-2**((j-i).bit_length()-1)
            else:raise ValueError('unknown grouping')
            require(0<=i<=k<j<=n,'non-causal carry edit')
            parts[i,j]=((i,k),(k+1,j))
            make(i,k)
            make(k+1,j)
        for j in range(1,n+1):make(0,j)
        return parts

    def material(self):return [list(self.jump),self.shape]


def bypass(net,shape=0):
    x=net.graph()
    return Bypass(tuple(j-x[0,j][0][1] for j in range(1,net.n+1)),shape)


def record(b,w,tree,compare=False):
    """Re-identify the exact physical state taps without changing the graph."""
    m=(len(b.initial)-1).bit_length()
    a,r,c=ports(m,w)
    g=Graph(2*w+m)
    ctrl=Control(g,[2*i for i in c])
    inp=tuple([2*i for i in row] for row in (a,r))
    g.out=b.render(ctrl,inp,tree,None)
    p,v,z=ctrl.column(b.cols,inp)
    initial=ctrl.signal(b.initial)
    x=initial,p[:-1],v[:-1],tree
    if hasattr(b,'encoding'):states=algebra.carries(g,*x,b.encoding)
    else:states=carries(g,*x)
    used=set(t>>1 for t in g.out)
    for j in range(len(g.gates)-1,g.n,-1):
        if j in used:used.update(t>>1 for t in g.gates[j])
    remap={k:k for k in range(g.n+1)}
    for i in sorted(used):
        if i>g.n:remap[i]=len(remap)
    pins=[remap.get(s>>1,-1) for s in states]
    h=g.prune()
    if compare:require(h.binary()==b.graph(w,tree).binary(),'probe changed implementation')
    return h,pins


@dataclass
class Field:
    gain:float
    arrival:float
    taps:np.ndarray
    bill:np.ndarray
    local:np.ndarray

    def density(self):
        return self.taps*self.local


def analytic(g,pins,mode):
    # Independent smooth criticality using unit delays. Count each gate
    # once for area. The polarity of an AIG edge costs no extra level.
    levels=np.array(g.level,dtype=np.float64)
    outputs=[t>>1 for t in g.out]
    peak=float(max(levels[o] for o in outputs))
    slope=1.25
    weights=np.zeros(len(levels))
    for o in set(outputs):weights[o]=math.exp((levels[o]-peak)*slope)
    weights/=weights.sum()
    for i in range(len(levels)-1,g.n,-1):
        a,b=(x>>1 for x in g.gates[i])
        w=1/(1+math.exp(min(50.,slope*(levels[b]-levels[a]))))
        weights[a]+=weights[i]*w
        weights[b]+=weights[i]*(1-w)
    active=np.asarray(pins)>=0
    return Field(float(g.score()[0]),peak,weights[pins]*active,active.astype(float),active.astype(float))


def assess(model,rows,head):
    if model is None:return [analytic(g,t,head) for g,t in rows]
    # Per-gate area, effective delay and exact reverse derivatives on
    # the same network. Never attach a synthetic output to a state tap.
    estimates,a,d,adj,v=score(model,[g for g,pins in rows],head,True)
    result=[]
    offset=0
    for j,(g,ids) in enumerate(rows):
        stop=int(v.ends[j])
        require(stop-offset==len(g.gates),'tap addresses')
        pos=np.array(ids,dtype=int)
        def at(y):return y[offset:stop].numpy()[pos].astype(float)*(pos>=0)
        result.append(Field(*estimates[j],at(adj),at(a),at(d)))
        offset=stop
    return result


def directions(field):
    # Clock pressure entering a path can exceed that on the next bit,
    # for instance when the readout itself dominates. Give priority
    # to stretches with consistently high *accumulated* sensitivity.
    pressure=field.density()[1:]
    price=field.bill[1:]
    total=np.mean(pressure)
    if total>1.e-12:pressure=pressure/total
    return pressure,price/max(np.mean(price),1.e-9)


def tests(a):
    bank=read(a.book)
    lib=library()
    torch.set_num_threads(1)
    torch.manual_seed(8619)
    model=load(a.model)[0] if a.model else Circuit()
    rng=random.Random(5960)
    z=Counter()
    begin=cpu()
    for i,r in enumerate(bank['parts']['train'][a.start:a.end],a.start):
        w=r['width']
        vals=restore(r)
        rel=Relation(vals,arm(r))
        traditional=lab.fix(Task(rel,lib),w)[1]
        row=algebra.contract(vals,arm(r),i%3,lib)
        ex=algebra.gate_seeds(row,[()],w,1)
        if not ex:continue
        samples=[]
        meta=[]
        for b in (traditional,ex[0][0]):
            for shape in range(4):
                jumps=tuple(rng.randint(1,min(j,14)) for j in range(1,w))
                c=Bypass(jumps,shape)
                g,pins=record(b,w,c,True)
                u,y=reference(vals,w)
                require(u.load(g)==y,'jump failed')
                samples.append((g,pins))
                meta.append((w,c))
                z.update(words=1,states=w,mapped=sum(t>=0 for t in pins))
        v=assess(model,samples,a.head)
        u=assess(None,samples,a.head)
        for h in v+u:
            p,q=directions(h)
            require(len(p)==w-1 and np.isfinite([p,q]).all() and
                    (h.taps<=1.0001).all() and (h.taps>=-1.e-6).all(),'adjoint values')
        z['parents']+=1
        if z['parents']%4==0 or i==a.start:
            print(i,dict(z),round(cpu()-begin,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--head',default='rtl')
    for k,v in dict(start=1970,end=1986).items():p.add_argument('--'+k,type=int,default=v)
    tests(p.parse_args())
