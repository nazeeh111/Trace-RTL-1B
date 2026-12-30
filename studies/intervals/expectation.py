"""Exact sharing probabilities for a distribution over prefix circuits.

There is one decision for each anchored interval [0,j]. The j-th choice
is a predecessor i<j. All unanchored suffixes use the same split rule.
The resulting random DAG shares arbitrary subtrees across outputs. We
compute expected cost of the *union*, without sampling the DAG. We also
propagate the expected exponential path sum and can round a distribution
to a single circuit without increasing a scalarized model objective.

These are facts about the model. The generated netlist still needs
independent equivalence, implementation and timing checks.
"""
from collect_spans import (Path,torch,sha,raw,require,Bypass,dataclass,np,json,math,
   time,random,Counter,defaultdict,lru_cache,code as dataset)
from itertools import product
from torch.nn.functional import one_hot


def code():return sha(Path(__file__).read_bytes()+dataset().encode())


@dataclass
class Menu:
    n:int
    shape:int
    x:torch.Tensor
    ends:torch.Tensor
    resources:torch.Tensor
    edges:torch.Tensor
    route:torch.Tensor
    demand:torch.Tensor
    mask:torch.Tensor
    full:tuple

    @property
    def r(self):return len(self.resources)

    def verify(self,p):
        require(p.ndim==3 and p.shape[1:]==(self.n,self.n)
             and bool((p>=0).all()) and bool((p[:,~self.mask]==0).all())
             and float((p.sum(2)-1).abs().max().detach())<2e-6,'invalid distribution')

    def table(self,trees):
        rows=[]
        for h in trees:
            require(h.shape==self.shape and h.n==self.n and
                all(1<=d<=j for j,d in enumerate(h.jump,1)),'illegal cut')
            rows.append([j-d for j,d in enumerate(h.jump,1)])
        return one_hot(torch.tensor(rows),self.n).double()

    def materialize(self,p):
        self.verify(p)
        require((p==p.round()).all(),'fractional circuit')
        return [Bypass(tuple(j-i for j,i in enumerate(row,1)),self.shape)
                      for row in p.argmax(2).tolist()]

    def occupancy(self,p):
        # For each (internal node, output j), sum probabilities of
        # choices at j that require that node. Events at j are disjoint.
        # A node is absent iff none of the independent decisions uses it.
        b=len(p)
        m=p.new_zeros((b,self.r*self.n))
        m.index_add_(1,self.demand,p.flatten(1).index_select(1,self.route))
        return 1-(1-m.view(b,self.r,self.n)).prod(2)

    def stagger(self,q):
        # Scatter one scalar per legal predecessor into the full matrix.
        return q.new_zeros((len(q),self.n*self.n)).index_copy_(
                           1,self.edges,q).view(-1,self.n,self.n)


@lru_cache(32)
def menu(n,shape=0):
    require(2<=n<=64 and 0<=shape<=3,'tree dimension')
    unanchored={}
    nodes=[]
    route=[]
    demand=[]
    edges=[]
    pairs=[]
    descriptors=[]
    full=[]
    for j in range(1,n+1):
        for i in range(j):
            edge=(j-1)*n+i
            edges.append(edge)
            # Construct independently in the same public instruction set.
            basis=[1]*n
            basis[j-1]=j-i
            tree=Bypass(tuple(basis),shape)
            steps=tree.graph()
            require(steps[0,j]==((0,i),(i+1,j)),'trigger')
            bundle=frozenset(k for k in steps if k[0]!=0)
            require(len(bundle)==j-i-1,'not a full interval')
            full.append(bundle)
            for r in sorted(bundle):
                if r not in unanchored:
                    unanchored[r]=len(nodes)
                    nodes.append((r[0]-1,r[1]))
                route.append(edge)
                demand.append(unanchored[r]*n+j-1)
            pairs.append((i,j))
            def depth(k):
                if k[0]==k[1]:return 0
                u,v=steps[k]
                return 1+max(depth(u),depth(v))
            d=j-i
            a=depth((i+1,j))
            descriptors.append([float(d!=1),float(i==0),i/n,j/n,d/n,math.log2(d)/6,
                      a/n,a/6,math.log1p(n-j)/4,math.log1p(i)/4,
                      float((j&(j-1))==0),float((d&(d-1))==0),
                      (j&-j)/n,(i&-i)/n,float(i>0 and i%d==0),float(j%d==0)])
    return Menu(n,shape,torch.tensor(descriptors),torch.tensor(pairs),torch.tensor(nodes),
        torch.tensor(edges),torch.tensor(route),torch.tensor(demand),
        torch.ones(n,n,dtype=torch.bool).tril(),tuple(full))


@dataclass
class Price:
    unit:torch.Tensor       # [B, R] shared summary
    payment:torch.Tensor    # [B, n, n] dependent output
    fixed:torch.Tensor      # [B] operand and instruction decoding
    through:torch.Tensor    # [B, n, n] predecessor to current carry
    local:torch.Tensor      # [B, n, n] summary arrival plus application
    tail:torch.Tensor       # [B, n+1] current carry to observable
    initial:torch.Tensor    # [B]
    beta:float=19.

    def cut(self,idx):
        return Price(*(v[idx] for v in self.arrays()),self.beta)

    def arrays(self):
        return self.unit,self.payment,self.fixed,self.through,self.local,self.tail,self.initial

    def freeze(self):
        return Price(*(v.detach().double() for v in self.arrays()),self.beta)

    def evaluate(self,h,p,separate=False):
        """Expected additive area and log of expected exponential path sum.

        P_j never depends on a later or current decision. Thus P_j and
        the selection at an output k>j factor exactly in expectation.
        The triangular solve evaluates all prefix outputs together.
        """
        p=p.double()
        b=len(p)
        if separate:
            # Charge every consumer independently as a control experiment.
            use=p.flatten(1).index_select(1,h.route)
            areas=(use*self.unit.index_select(1,h.demand//h.n)).sum(1)
        else:
            areas=(h.occupancy(p)*self.unit).sum(1)
        areas=areas+self.fixed+(self.payment*p).sum((1,2))
        beta=self.beta
        m=p*(self.through.double()*beta).exp()
        init=(self.initial.double()*beta).exp().view(-1,1)
        extra=(p*(self.local.double()*beta).exp()).sum(2)+init*m[:,:,0]
        matrix=-torch.nn.functional.pad(m[:,:,1:],(0,1))
        z=torch.linalg.solve_triangular(matrix,extra[:,:,None],upper=False,unitriangular=True)
        signals=torch.cat([init.expand(b,-1),z.squeeze(2)],1)
        cost=(signals*(self.tail.double()*beta).exp()).sum(1)
        return areas,cost.log()/beta


def metric(h,price,p,fee,separate=False):
    a,t=price.evaluate(h,p,separate)
    return a+t*fee


def round_plan(h,price,p,fee,check=False,separate=False):
    """Parallel conditional expectation rounding, one row per circuit.

    Expected area and exponential path sum are affine in any one row.
    Their scalarization after taking a positive multiple of the logarithm
    is concave in that row. A vertex minimizing the tangent is therefore
    safe. The row with the largest predicted improvement moves first.
    """
    h.verify(p)
    require((torch.as_tensor(fee)>=0).all(),'negative timing price')
    price=price.freeze()
    p=p.detach().double()
    p=p/p.sum(2,keepdim=True)
    ids=torch.arange(len(p))
    left=(p.max(2).values<1.)
    # Normalize exact one-hot states if input probabilities underflow.
    left|=((p>0).sum(2)>1)
    previous=None
    while left.any():
        p.requires_grad_(True)
        y=metric(h,price,p,fee,separate)
        grad=torch.autograd.grad(y.sum(),p)[0]
        require(torch.isfinite(y).all() and torch.isfinite(grad).all(),'nonfinite derivative')
        if check and previous is not None:require((y<=previous+1.e-7).all(),'rounding increased')
        previous=y.detach()
        with torch.no_grad():
            shift=grad-(grad*p).sum(2,keepdim=True)
            drop,edge=shift.masked_fill(~h.mask,float('inf')).min(2)
            k=drop.masked_fill(~left,float('inf')).argmin(1)
            ix=ids[left.any(1)]
            j=k[ix]
            p[ix,j,:]=0.
            p[ix,j,edge[ix,j]]=1.
            left[ix,j]=False
    p=p.detach()
    if check and previous is not None:
        require((metric(h,price,p,fee,separate)<=previous+1.e-7).all(),'terminal increase')
    return p

def scalar(price,h,p,jump):
    split=[j-k for j,k in enumerate(jump,1)]
    actual=Bypass(tuple(jump),h.shape).graph()
    bundle={(i-1,j) for i,j in actual if i}
    m=price.beta
    pa=1.
    arc=0.
    paths=[[price.initial[0].item()]]
    starts=price.fixed[0].item()
    tail=price.tail[0].tolist()
    measured={tuple(k):q for k,q in zip(h.resources.tolist(),price.unit[0].tolist())}
    for j,i in enumerate(split):
        pa*=p[0,j,i].item()
        arc+=price.payment[0,j,i].item()
        paths.append([d+price.through[0,j,i].item() for d in paths[i]]+
                     [price.local[0,j,i].item()])
    actual=[v+suffix for values,suffix in zip(paths,tail,strict=True) for v in values]
    expo=sum(math.exp(m*x) for x in actual)
    return pa,starts+arc+sum(measured[k] for k in sorted(bundle)),expo,max(actual)


def test():
    torch.set_num_threads(1)
    torch.manual_seed(65536)
    t=time.process_time()
    max_error=0.
    trials=0
    witnesses=0
    for n in range(2,7):
        for shape in range(4):
            h=menu(n,shape)
            def values(*args):return torch.rand(1,*args,dtype=torch.float64)
            fees=Price(values(h.r),values(n,n),values(),.12*values(n,n),
                       .3*values(n,n),.25*values(n+1),values()*.18)
            z=values(n,n)*6
            prob=z.masked_fill(~h.mask,-torch.inf).softmax(2)
            h.verify(prob)
            a,timing=fees.evaluate(h,prob)
            paid,delay,avg,probability=0.,0.,0.,0.
            for jump in product(*[range(1,j+1) for j in range(1,n+1)]):
                f,area,e,clock=scalar(fees,h,prob,jump)
                paid+=f*area
                delay+=f*e
                avg+=f*clock
                probability+=f
                trials+=1
            gap=max(abs(paid-a.item()),abs(math.log(delay)/fees.beta-timing.item()),abs(probability-1))
            require(gap<1e-9 and avg<=timing.item()+1.e-9,'different expectation')
            max_error=max(max_error,gap)
            fixed=round_plan(h,fees,prob.expand(4,-1,-1),
                       torch.tensor([0.,.6,3.,15.],dtype=torch.float64),True)
            require((fixed==h.table(h.materialize(fixed))).all(),'lost circuit')
            witnesses+=len(fixed)
    for n in (11,15,23,31,63):
        h=menu(n,2)
        fees=Price(values(h.r),values(n,n),values(),.12*values(n,n),
                       .27*values(n,n),.15*values(n+1),values()*.3)
        p=values(n,n).masked_fill(~h.mask,-torch.inf).softmax(2)
        fixed=round_plan(h,fees,p,2.,True)
        require(len(h.materialize(fixed))==1,'large size')
        witnesses+=1
    print('exhaustive',trials,'maximum error',max_error,'rounded',witnesses,
          'cpu',time.process_time()-t,flush=True)


if __name__=='__main__':test()
