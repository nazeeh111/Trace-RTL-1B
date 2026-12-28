"""Synthesize every requested set of two-input Boolean responses.

A physical bit slice may read two local bits and any number of scalar
controls shared by every lane. At a leaf these controls can independently
choose the constants zero or one for each global assignment. Consequently
an entire formula is characterized, for representability, by the set of
four-bit truth tables which its controls can realize. Bottom-up closure
under the gate alphabet yields an exact tree cost ignoring global wires.
This is not an exact DAG-area, mapped-area or delay model.
"""
from symbols import (scalar,variable,op,flip,basis,validate,require,sha,raw,time,
                     Path,Counter,lru_cache,itertools,dataclass)
from array import array


def code():return sha(Path(__file__).read_bytes())


@lru_cache(65536)
def members(s):return tuple(i for i in range(16) if s>>i&1)


@lru_cache(65536)
def negate(s):return sum(1<<(15-i) for i in members(s))


def logic(name,x,y=None,z=None):
    if name=='n':return x^15
    if name=='and':return x&y
    if name=='xor':return x^y
    if name=='mux':return (~x&y)|(x&z)
    raise ValueError(name)


def product(name,masks):
    for inputs in itertools.product(*(members(v) for v in masks)):
        yield logic(name,*inputs),inputs


def closure(name,masks):
    target=0
    for table,_ in product(name,masks):
        target|=1<<table
        if target==65535:break
    return target


@dataclass(frozen=True,slots=True)
class Witness:
    tag:str
    children:tuple


class Catalogue:
    def __init__(self,prices=(3,6,7)):
        start=time.process_time()
        self.weights=dict(zip(('and','xor','mux'),prices,strict=True))
        bound=self.weights['mux']*3
        require(0<min(prices) and bound<255,'price out of range')
        self.bank={}
        self.known={}
        self.levels=[[] for _ in range(bound+1)]
        self.metrics=Counter()
        for k,name in [(1<<10,'a'),(1<<12,'b'),(32769,'s')]:self.put(0,k,name,())
        for cost in range(1,bound+1):
            for tag,price in self.weights.items():
                budget=cost-price
                if budget<0:continue
                if tag=='mux':
                    for i in range(budget+1):
                        for j in range((budget-i)//2+1):
                            k=budget-i-j
                            self.extend(tag,cost,(i,j,k))
                else:
                    for j in range(budget//2+1):self.extend(tag,cost,(j,budget-j))
            if 65535 in self.bank:break
        require(65535 in self.bank,'missing universal tree')
        # Subset minimum of the witness costs. Retain the generating
        # superset for reconstruction, including rows with no demand.
        self.recipe=array('H',[0])*65536
        self.cost=bytearray([255])*65536
        for s,w in self.known.items():
            self.cost[s]=w
            self.recipe[s]=s
        for i in range(16):
            bit=1<<i
            for a in range(0,65536,bit*2):
                for t in range(a,a+bit):
                    u=t|bit
                    if self.cost[u]<self.cost[t]:
                        self.cost[t]=self.cost[u]
                        self.recipe[t]=self.recipe[u]
        require(max(self.cost)==self.known[65535],'subset dynamic program')
        self.elapsed=time.process_time()-start

    def put(self,cost,key,name,args):
        if key in self.bank:return
        self.bank[key]=Witness(name,args)
        self.known[key]=cost
        self.levels[cost].append(key)
        dual=negate(key)
        if dual!=key:self.put(cost,dual,'n',(key,))

    def extend(self,tag,cost,levels):
        # Complemented first argument of a MUX is equivalent to
        # exchanging its arms. Keep both control polarities when
        # the arm order is restricted by price.
        for args in itertools.product(*(self.levels[i] for i in levels)):
            if args[-2]>args[-1] and levels[-2]==levels[-1] and tag!='mux':continue
            self.metrics[tag]+=1
            key=closure(tag,args)
            if key in self.bank:continue
            if any((s&key)==key for s in self.bank):continue
            self.put(cost,key,tag,args)

    def lower(self,table,m,inputs=None):
        """One vector of 4-bit local truth tables. None means unobserved."""
        require(len(table)==1<<m,'row count')
        left,right=inputs or (variable(0),variable(1))
        full=basis(m)[0]
        care=sum(1<<i for i in set(table) if i is not None)
        start=self.recipe[care]
        require(care&start==care,'witness')
        def visit(mask,demand):
            term=self.bank[mask]
            k=term.tag
            if k=='a':return left
            if k=='b':return right
            if k=='s':return scalar(sum(1<<j for j,x in enumerate(demand) if x==15))
            mapping={}
            for value,combo in product(k,term.children):mapping.setdefault(value,combo)
            needed=[mapping[x] if x is not None else (None,)*len(term.children) for x in demand]
            choices=[visit(v,seq) for v,seq in zip(term.children,zip(*needed,strict=True),strict=True)]
            return flip(choices[0],full) if k=='n' else op(k,full,*choices)
        return visit(start,table)

    def check(self):
        require(all(self.cost[negate(s)]==self.cost[s] and self.recipe[s]&s==s
                    for s in range(65536)),'closure symmetry')
        for s in self.bank:
            rows=members(s)+(None,)*(16-len(members(s)))
            v=self.lower(rows,4)
            validate(v,2,4,tuple((15^t,t) if t is not None else (0,0) for t in rows))
        require(self.cost[1<<8]<=3 and self.cost[1<<6]<=6,'singleton')
        return dict(self.metrics)


@lru_cache(8)
def library(prices=(3,6,7)):return Catalogue(prices)


if __name__=='__main__':
    model=library()
    print('PASS',len(model.bank),dict(Counter(model.cost)),model.check(),round(model.elapsed,3),
          sha(bytes(model.cost)),flush=True)
