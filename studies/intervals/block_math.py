"""Exact expectation and search over *groups* of correlated carry edits.

Inside a block the decisions need not be independent. A categorical
action chooses a complete predecessor vector. All edges stay within the
block except for the incoming carry. The local exponential arrival sum
is affine in that incoming value, as is the outgoing exponential carry.
Each action therefore has five coefficients, including the union price
of the resources it uses. Each distinct interval is charged once.

Different blocks have disjoint unanchored intervals. Independent draws
of block actions compose by multiplying their expected affine operators.
The logarithm is applied after averaging the path sum. The result is an
exact expectation for the path sum, not for a realized STA delay.
"""
from block_moves import (
    Path, Prefix, bundle, classical, groups, lru_cache, shift, require, sha,
    dataclass, code as geometry,
)
from collect_spans import torch, np, time
from itertools import product
from math import prod


def code():
    return sha(Path(__file__).read_bytes()+geometry().encode())


@dataclass
class Terms:
    fixed: torch.Tensor
    unit: torch.Tensor
    payment: torch.Tensor
    through: torch.Tensor
    local: torch.Tensor
    tail: torch.Tensor
    initial: torch.Tensor
    beta: float = 19.

    def arrays(self):
        return (self.fixed, self.unit, self.payment, self.through,
                self.local, self.tail, self.initial)

    def cut(self, indices):
        return Terms(*(x[indices] for x in self.arrays()), self.beta)

    @property
    def n(self):
        return self.payment.size(-1)

    def verify(self):
        b, n = len(self.fixed), self.n
        expected = [(b,), (b,n*n), *((b,n,n),)*3, (b,n+1), (b,)]
        require([tuple(x.shape) for x in self.arrays()]==expected and self.beta>0,
                'term dimensions')
        require(all(torch.isfinite(x).all() for x in self.arrays()), 'nonfinite terms')


def occupancy(n, first, jump, separate):
    """Place an interval [i,j] at (j-1,i-1)."""
    count = np.zeros(n*n, np.float32)
    for j,d in enumerate(jump,first):
        require(1 <= d <= j-first+1, 'external predecessor')
        for a,b in bundle(j-d+1,j):
            idx = (b-1)*n+a-1
            count[idx] = count[idx]+1. if separate else 1.
    return count


def design(n, trees, separate=False):
    split = np.arange(1,n+1)[None]-np.asarray([x.jump for x in trees],dtype=np.int64)
    incidence = np.stack([occupancy(n,1,t.jump,separate) for t in trees])
    return torch.from_numpy(split), torch.from_numpy(incidence)


def direct(terms, split, incidence):
    """Per-circuit evaluation using the original scalar carry recurrence."""
    p = terms
    n = p.n
    require(split.shape==(len(p.fixed),n), 'split dimensions')
    select = lambda x: x.gather(2,split[:,:,None]).squeeze(2).double()
    area = p.fixed.double() + (incidence*p.unit.double()).sum(1)+select(p.payment).sum(1)
    carry = (p.beta*select(p.through)).exp()
    local = (p.beta*select(p.local)).exp()
    root = (p.initial.double()*p.beta).exp()[:,None]
    source = local + root*carry*(split==0)
    entries = -carry*(split!=0)
    lhs = entries.new_zeros(len(carry),n,n).scatter(2,(split-1).clamp_min(0)[:,:,None],
                                                   entries[:,:,None])
    values = torch.linalg.solve_triangular(lhs,source[:,:,None],upper=False,
                                           unitriangular=True).squeeze(2)
    mass = (torch.cat([root,values],1)*(p.tail.double()*p.beta).exp()).sum(1)
    return area, mass


def time_metric(area, mass, beta):
    return torch.stack((area,mass.log()/beta),-1)


def options(m):
    # Every block offset, plus conventional local reductions and sparse
    # skips. Duplicate programs receive only one index.
    ids = range(1,m+1)
    rows = [shift(m,s) for s in range(m)]
    rows += [tuple(j & -j for j in ids), tuple(m if j==m else 1 for j in ids),
             tuple(2 if j%2==0 else 1 for j in ids),tuple(1+(j-1)%4 for j in ids)]
    return tuple(dict.fromkeys(rows))


@dataclass
class Block:
    start: int
    stop: int
    actions: tuple
    predecessor: torch.Tensor
    demand: torch.Tensor


@lru_cache(None)
def blocks(n, separate=False):
    result = []
    for start,stop in groups(n):
        local = options(stop-start)
        jumps = torch.tensor(local)
        prev = torch.arange(1,stop-start+1)[None]-jumps
        demand = torch.from_numpy(np.stack([occupancy(n,start,t,separate) for t in local]))
        result.append(Block(start,stop,local,prev,demand))
    return tuple(result)


def realize(table, ids):
    return Prefix(sum((b.actions[int(j)] for b,j in zip(table,ids,strict=True)),()))


@lru_cache(None)
def atlas(n):
    table = blocks(n)
    rows = torch.tensor(list(product(*(range(len(b.actions)) for b in table))))
    programs = [realize(table,row) for row in rows.tolist()]
    require(len(set(programs))==len(rows), 'duplicate program')
    for name in ('linear','bk','sk'):
        require(classical(n,name) in programs, 'missing standard')
    return rows, programs


@dataclass
class Transfer:
    root: torch.Tensor
    price: torch.Tensor
    exposure: torch.Tensor
    matrix: tuple
    beta: float

    def score(self, columns):
        z = self.root[:,None]
        area = self.price[:,None]
        mass = self.exposure[:,None]
        for coeff in columns:
            bill, a, b, c, d = coeff.unbind(-1)
            area = area+bill
            mass = mass+c*z+d
            z = a*z+b
        return area,mass

    def grid(self, rows):
        columns = [m[:,ids] for m,ids in zip(self.matrix,rows.T,strict=True)]
        return self.score(columns)

    def average(self, weights):
        columns = [(m*p[:,:,None]).sum(1,keepdim=True)
                   for m,p in zip(self.matrix,weights,strict=True)]
        return self.score(columns)


def transfer(terms, separate=False):
    """Precompute the five coefficients for every block and every cell."""
    p = terms
    p.verify()
    batch = len(p.fixed)
    exp = lambda x:(p.beta*x.double()).exp()
    start = exp(p.initial)
    t = exp(p.tail)
    arcs, local = exp(p.through), exp(p.local)
    columns = []
    for block in blocks(p.n,separate):
        base = block.start-1
        bill = p.unit.double() @ block.demand.double().T
        zero = torch.zeros_like(bill)
        slope = [torch.ones_like(bill)]
        intercept = [zero]
        c = d = zero
        for j,pr in enumerate(block.predecessor.T,block.start):
            # The sole cross-block input is carry number base.
            pos = pr+base
            bill = bill+p.payment[:,j-1,pos].double()
            take = pr[None,:,None].expand(batch,-1,-1)
            def prev(xs):
                return torch.stack(xs,-1).gather(2,take).squeeze(2)
            weight = arcs[:,j-1,pos]
            a = weight*prev(slope)
            b = weight*prev(intercept)+local[:,j-1,pos]
            slope.append(a)
            intercept.append(b)
            c = c+t[:,j,None]*a
            d = d+t[:,j,None]*b
        columns.append(torch.stack([bill,a,b,c,d],-1))
    return Transfer(start,p.fixed.double(),start*t[:,0],tuple(columns),p.beta)


def conditional(t, probabilities, fees):
    """Condition one block at a time on the best complete action.

    Compute all exact conditional scores from one prefix and one suffix
    sweep. Holding the other action distributions fixed, area and path
    mass are affine in a block distribution. The scalarized objective
    with log mass is concave on this simplex. Fixing its best vertex
    cannot increase it. The next block is chosen by largest decrease.
    """
    batch = len(t.price)
    require(fees.shape==(batch,) and (fees>=0).all(), 'negative price')
    require(len(probabilities)==len(t.matrix), 'proposal length')
    weights = []
    for p,m in zip(probabilities,t.matrix):
        require(p.shape==m.shape[:2] and (p>=0).all()
                and (p.sum(1)-1.).abs().max()<2.e-6, 'proposal')
        weights.append(p.double()/p.double().sum(1,keepdim=True))
    score = lambda a,z: a+fees[:,None]*z.log()/t.beta
    history = [score(*t.average(weights))[:,0]]
    frozen = torch.zeros(batch,len(weights),dtype=torch.bool)
    ids = torch.arange(batch)
    for _ in range(len(weights)):
        means = [(m*p[:,:,None]).sum(1) for m,p in zip(t.matrix,weights)]
        state = t.root
        area = t.price
        mass = t.exposure
        before = []
        for m in means:
            before.append((area,state,mass))
            bill,a,b,c,d = m.unbind(1)
            area = area+bill
            mass = mass+c*state+d
            state = a*state+b
        future = torch.zeros_like(area)
        slope = intercept = future
        candidates = []
        for j in range(len(weights)-1,-1,-1):
            cost,z,w = [v[:,None] for v in before[j]]
            bill,a,b,c,d = t.matrix[j].unbind(2)
            y = w+c*z+d+slope[:,None]*(a*z+b)+intercept[:,None]
            values = score(cost+bill+future[:,None],y)
            candidates.append(values.min(1))
            q,a,b,c,d = means[j].unbind(1)
            future = future+q
            slope,intercept = c+slope*a, d+intercept+slope*b
        candidates.reverse()
        values = torch.stack([x.values for x in candidates],1)
        index = values.masked_fill(frozen,float('inf')).argmin(1)
        for j,(p,rec) in enumerate(zip(weights,candidates)):
            chosen = ids[index==j]
            p[chosen] = 0.
            p[chosen,rec.indices[chosen]] = 1.
        frozen[ids,index] = True
        value = score(*t.average(weights))[:,0]
        require((value-values[ids,index]).abs().max()<1.e-7, 'conditional replay')
        require((value<=history[-1]+1.e-7).all(), 'nonmonotone conditioning')
        history.append(value)
    return torch.stack([p.argmax(1) for p in weights],1),torch.stack(history,1)



def check():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(6411)
    start = time.process_time()
    cases = count = rounded = 0
    error = 0.
    for n in (3,7,11,15,23,31):
        def rand(*shape):
            return torch.rand(3,*shape,dtype=torch.float64,generator=rng)
        price = Terms(100+rand(),rand(n*n),rand(n,n)-.5,rand(n,n)*.075,
                      rand(n,n)*.55,rand(n+1)*.20,rand()*.54)
        ids,trees = atlas(n)
        for separate in (False,True):
            table = transfer(price,separate)
            a,z = table.grid(ids)
            for begin in range(0,len(ids),64):
                cells = list(range(begin,min(len(ids),begin+64)))
                split,demand = design(n,[trees[j] for j in cells],separate)
                for k in range(3):
                    chosen = price.cut(torch.full((len(cells),),k,dtype=torch.long))
                    x,y = direct(chosen,split,demand)
                    gap = max((x-a[k,cells]).abs().max().item(),
                              (y/z[k,cells]-1).abs().max().item())
                    require(gap<1.e-9,'different scalar and block evaluation')
                    error = max(error,gap)
                    cases += len(cells)
            p = [(rand(m.shape[1])*5).softmax(1) for m in table.matrix]
            weights = prod(v[:,j] for v,j in zip(p,ids.T))
            x,y = table.average(p)
            gap = max((x-(weights*a).sum(1,keepdim=True)).abs().max().item(),
                      (y/(weights*z).sum(1,keepdim=True)-1.).abs().max().item())
            require(gap<1.e-9,'expectation mismatch')
            error = max(error,gap)
            fee = torch.tensor([0.,15.,180.],dtype=torch.float64)
            selected,track = conditional(table,p,fee)
            for k in range(3):
                idx = torch.where((ids==selected[k]).all(1))[0]
                actual = a[k,idx]+fee[k]*z[k,idx].log()/table.beta
                require(len(idx)==1 and abs(actual.item()-track[k,-1].item())<1.e-9,
                        'terminal circuit')
                require(actual.item()>=float((a[k]+fee[k]*z[k].log()/table.beta).min())-1.e-9,
                        'invalid lower bound')
                rounded += 1
            count += len(ids)
    print('programs',count,'direct evaluations',cases,'rounded',rounded,'max error',error,
          'CPU',time.process_time()-start)


if __name__ == '__main__':
    check()
