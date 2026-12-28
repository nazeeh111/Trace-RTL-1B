"""Factor signed and masked movements into partial switch networks.

Use one simple path for every output and every control valuation.
The paths are permutations before padding. A disabled path can be
cut at any point, including inside a switch. Other paths passing
through the same switch in different control scenarios must survive.
This is a synthesis problem, not a reason to exclude a scenario.

Layers below are in *output-to-input* order. Data flows in reverse.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'weave'))
from program import (library,require,sha,raw,cpu,time,json,Counter,resource,zlib,db_open,
               random,np,argparse,lru_cache,dataclass)
from matrix import Control,Graph,code as engine
from symbols import basis
from dataclasses import replace
from itertools import permutations,product
from functools import cached_property


def code():return sha(Path(__file__).read_bytes()+engine().encode())


def packed(matrix):
    # One arbitrary-precision column mask per wire.
    mask=np.packbits(matrix,axis=0,bitorder='little').T
    return tuple(int.from_bytes(t,'little') for t in mask)


@dataclass(frozen=True)
class Motion:
    width:int
    offsets:tuple
    invalid:tuple
    ignore:tuple

    @property
    def n(self):return len(self.offsets)
    @property
    def k(self):return self.width.bit_length()-1
    @property
    def full(self):return (1<<self.n)-1
    @property
    def ctrl(self):return self.n.bit_length()-1

    def __post_init__(self):
        require(4<=self.width<=128 and (1<<self.k)==self.width,'width')
        require(1<=self.ctrl<=11 and self.n==1<<self.ctrl,'controls')
        require(len(self.invalid)==len(self.ignore)==self.n and
              all(not (a&b) and a>=0 and b>=0 and (a|b)<1<<self.width
                  for a,b in zip(self.invalid,self.ignore,strict=True)),'mask')

    def image(self):
        # -1 means use the shared fill input. -2 marks a disconnected
        # output, which must be proved dead separately by the caller.
        m=self.width
        words=np.arange(m)[None,:]
        y=(words+np.array(self.offsets)[:,None])%m
        rows=lambda x:np.unpackbits(np.frombuffer(b''.join(v.to_bytes((m+7)//8,'little')
                          for v in x),np.uint8).reshape(self.n,-1),axis=1,
                          bitorder='little')[:,:m].astype(bool)
        y[rows(self.invalid)]=-1
        y[rows(self.ignore)]=-2
        return y


def shifts(width,narrow=False,mode='mixed'):
    require(mode in ('left','right','mixed'),'direction')
    offsets=[]
    invalid=[]
    unused=[]
    for i in range(width*(1+int(narrow))*(1+int(mode=='mixed'))):
        upper=i//width
        left=bool(upper&1) if mode=='mixed' else mode=='left'
        small=narrow and (upper>>(mode=='mixed'))&1
        span=width>>int(small)
        count=i%span
        delta=-count if left else count
        offsets.append(delta)
        invalid.append(sum(1<<j for j in range(span) if not 0<=j+delta<span))
        unused.append((1<<width)-(1<<span))
    return Motion(width,tuple(offsets),tuple(invalid),tuple(unused))


@dataclass(frozen=True)
class Plan:
    order:tuple
    strides:tuple
    cut:int
    align:int=0
    style:str='rotate'
    merge:str='mux'
    decode:tuple=()

    def encode(self):
        return [self.order,self.strides,self.cut,self.align,self.style,self.merge,self.decode]

    @classmethod
    def read(cls,v):return cls(tuple(v[0]),tuple(v[1]),*v[2:6],tuple(v[6]))


def ladder(k,cut=0,reverse=False,style='rotate',merge='mux'):
    return Plan(tuple(reversed(range(k))) if reverse else tuple(range(k)),
                (1,)*k,cut,0,style,merge)


@dataclass(frozen=True)
class Layer:
    alternate:tuple
    right:tuple
    pad:tuple
    free:tuple

    def key(self):return (self.alternate,self.right,self.pad,self.free)


@dataclass(frozen=True)
class Pathway:
    leaves:tuple
    layers:tuple
    input_pad:tuple
    input_free:tuple
    cut:int
    tag:str


def adjust(s,p):
    # Invert an arbitrary signed odd radix basis modulo width.
    n,k=s.n,s.k
    off=np.asarray(s.offsets,np.int32)%s.width
    remaining=(off-p.align)%s.width
    bits=[]
    for j,c in enumerate(p.strides):
        require(c%2 and abs(c)<s.width,'stride')
        on=(remaining>>j)&1
        remaining-=on*(c<<j)
        bits.append(on)
    require(not np.any(remaining%s.width),'not a basis')
    return off,bits


def build(s,p):
    """Compute control tables without constructing the implementation."""
    n,m,k=s.n,s.width,s.k
    require(len(p.strides)==k and sorted(p.order)==list(range(k)) and
             0<=p.cut<=k and 0<=p.align<m and p.style in ('rotate','cross','fold') and
             p.merge in ('mux','split','factor','clear'),'program')
    off,bits=adjust(s,p)
    goal=s.image()
    start=np.broadcast_to(np.arange(m),(n,m))
    pos=start.copy()
    query=np.arange(n)[:,None]
    target=(start+off[:,None])%m
    source=target
    if p.style=='fold':
        # A triangular relabeling of the input side preserves
        # invertibility for every order of source/destination bits.
        z=np.arange(m,dtype=np.int64)
        wires=(sum(((z>>j)&1)*(p.strides[j]<<j) for j in range(k))+p.align)%m
        require(np.unique(wires).size==m,'fold')
        source=wires.argsort()[target]
    stages=[]
    empty=(0,)*m
    padded=goal<0
    for t,j in enumerate(p.order):
        # Once the path has been padded, all remaining switch settings
        # on that path are genuinely don't-care. At the cut they are
        # care for the fill function, not for the original switch.
        pad=goal==-1 if t==p.cut else np.zeros_like(padded)
        free=(goal==-2) if t<=p.cut else padded
        if p.style=='rotate':
            alt=(np.arange(m)+(p.strides[j]<<j))%m
            enable=np.broadcast_to(bits[j][:,None],pos.shape)
        else:
            # A partial choice of source and destination bit positions
            # is a permutation for translations modulo powers of two.
            alt=np.arange(m)^(1<<j)
            enable=((source^pos)>>j)&1
        place=np.empty_like(pos)
        place[query,pos]=np.asarray(start)
        require(np.array_equal(pos[query,place],start),'nonpermutation at cut')
        stages.append(Layer(tuple(map(int,alt)),packed(enable[query,place]),
                             packed(pad[query,place]),packed(free[query,place])))
        pos=np.where(enable,alt[pos],pos)
    leaves=tuple(map(int,(np.arange(m)+(p.align if p.style=='rotate' else 0))%m))
    if p.style=='fold':leaves=tuple(map(int,wires))
    require(np.array_equal(np.array(leaves)[pos],target),'movement')
    place=np.empty_like(pos)
    place[query,pos]=np.asarray(start)
    free=packed(((goal==-2) if k==p.cut else padded)[query,place])
    pad=packed((goal==-1)[query,place]) if k==p.cut else empty
    return Pathway(leaves,tuple(stages),pad,free,p.cut,sha(raw(p.encode())))


from symbols import cof,support


@lru_cache(50000)
def relax(d,one,zero,order):
    require(not one&zero,'conflict')
    if not one:return 0
    if not zero:return basis(d)[0]
    for i in order:
        a,b=cof(d,one,i)
        c,e=cof(d,zero,i)
        if not (a& e or b&c):one,zero=a|b,c|e
    return one


class Select:
    def __init__(self,g,ctrl,order,counts):
        self.g=g
        self.d=len(ctrl)
        self.full=basis(self.d)[0]
        self.logic=Control(g,ctrl,order)
        self.order=tuple(order) or tuple(reversed(range(self.d)))
        require(sorted(self.order)==list(range(self.d)),'control order')
        self.counts=counts

    def mask(self,t,unused=0):
        full=self.full
        if not unused:return self.logic.lower(t)
        hi,lo=t&~unused,full&~(t|unused)
        if not hi:return 0
        if not lo:return 1
        # Try the unrestricted truth table first if it already has
        # an implementation in this control circuit.
        if t in self.logic.logic.memo:return self.logic.lower(t)
        x=relax(self.d,hi,lo,self.order)
        y=relax(self.d,hi,lo,self.order[::-1])
        best=min([t,x,y],key=lambda v:(int(v not in self.logic.logic.memo),
                                      support(self.d,v).bit_count()))
        require(not (best&lo) and (best&hi)==hi,'invalid relaxation')
        return self.logic.lower(best)

    def gate(self,a,b,right,pad,free,fill,mode):
        g=self.g
        full=self.full
        mask=self.mask
        require(not pad&free,'overlap')
        if free==full:
            self.counts['dead']+=1
            return 0
        if pad|free==full:
            self.counts['fill']+=1
            return fill
        if not pad or mode=='mux':
            sel=mask(right,pad|free)
            q=g.MUX(sel,a,b)
            return g.MUX(mask(pad,free),q,fill) if pad else q
        if mode=='factor':
            # A signal agreeing with fill can bypass one of the two ANDs.
            ka,kb=(full^right)&~pad,right&~pad
            mode='left' if ka.bit_count()<kb.bit_count() else 'right'
            if mode=='left':
                return g.MUX(mask(ka,free),g.MUX(mask(pad,ka|free),b,fill),a)
            return g.MUX(mask(kb,free),g.MUX(mask(pad,kb|free),a,fill),b)
        if mode=='clear':
            # The original select can be reused to insert fill on one
            # leg when the pad is wholly contained in its care set.
            if not pad&right:
                return g.MUX(mask(right,free),g.MUX(mask(pad,right|free),a,fill),b)
            if not pad&~right:
                return g.MUX(mask(right,free),a,g.MUX(mask(pad,(full^right)|free),b,fill))
        u=g.AND(mask((full^right)&~pad,free),a)
        v=g.AND(mask(right&~pad,free),b)
        return g.OR(g.OR(u,v),g.AND(mask(pad,free),fill))


def emit(g,words,amount,fill,p,r):
    """Materialize a circuit. The optional fill wire can be constant."""
    width=len(words)
    counts=Counter()
    f=Select(g,amount,p.decode,counts)
    xs=[g.MUX(f.mask(r.input_pad[j],r.input_free[j]),words[r.leaves[j]],fill)
             for j in range(width)]
    for step in reversed(r.layers):
        xs=[f.gate(xs[i],xs[j],step.right[i],step.pad[i],step.free[i],fill,p.merge)
                     for i,j in enumerate(step.alternate)]
    return xs


def compile(s,p,zero=False):
    g=Graph(s.width+s.ctrl+int(not zero))
    words=[2*(j+1) for j in range(s.width)]
    ctrl=[2*(j+1+s.width) for j in range(s.ctrl)]
    g.out=emit(g,words,ctrl,0 if zero else 2*g.n,p,build(s,p))
    return g.prune()


def simulate(s,g,zero=False):
    # Full control assignments in parallel. Evaluate zero, all one-hot
    # words and fill separately. All gates combine controls with one
    # variable data input at a time, but this test alone is not a proof.
    expected=s.image()
    full,ctrl=basis(s.ctrl)
    require(len(g.out)==s.width and g.n==s.width+s.ctrl+(not zero),'ports')
    for src in range(-1,s.width):
        pins=[0]+[full if i==src else 0 for i in range(s.width)]+list(ctrl)
        if not zero:pins.append(full if src==-1 else 0)
        def read(lit):return pins[lit>>1]^(full if lit&1 else 0)
        for a,b in g.gates[g.n+1:]:pins.append(read(a)&read(b))
        wanted=packed(expected==src) if src!=-1 or not zero else (0,)*s.width
        free=packed(expected==-2)
        require(all(not ((read(t)^want)&~f) for t,want,f in zip(g.out,wanted,free,strict=True)),
                    'simulation '+str(src))
    return s.n*(s.width+1)


def prove(s,g,zero=False):
    # Independent exact proof. Fix a control value and propagate signed
    # single-input functions through the concrete AIG. An intermediate
    # expression outside this domain is unknown. Zero can suppress it.
    # Unknown on any demanded output fails the proof.
    expected=s.image()
    require(g.n==s.width+s.ctrl+(not zero) and len(g.out)==s.width,'graph dimensions')
    base=np.arange(s.width+1,dtype=np.int32)*2
    pins=np.empty((len(g.gates),s.n),np.int32)
    pins[:len(base)]=base[:,None]
    z=np.arange(s.n)
    for i in range(s.ctrl):pins[s.width+1+i]=(z>>i)&1
    if not zero:pins[g.n]=g.n*2
    for i,(x,y) in enumerate(g.gates[g.n+1:],g.n+1):
        require(0<=x<2*i and 0<=y<2*i,'not a DAG')
        a,b=pins[x>>1]^(x&1),pins[y>>1]^(y&1)
        # Negative sentinels always denote unknown. Even equality
        # or complementation of two such sentinels proves nothing.
        cancel=(a>=0)&(b>=0)&((a^b)==1)
        pins[i]=np.where((a==0)|(b==0)|cancel,0,
                  np.where(a==1,b,np.where((b==1)|(a==b),a,-2)))
    v=np.asarray(g.out)
    require((v>=0).all() and (v<2*len(pins)).all(),'output range')
    actual=(pins[v>>1]^(v&1)[:,None]).T
    want=np.where(expected==-1,0 if zero else 2*g.n,2*(1+expected))
    require(np.all((expected==-2)|(actual==want)),'wrong shift')
    return int((expected!=-2).sum())


def tests(a):
    rng=random.Random(29071)
    stats=Counter()
    t=cpu()
    for i in range(a.count):
        m=rng.choice([4,8,16,32])
        k=m.bit_length()-1
        s=shifts(m,rng.randrange(2),rng.choice(['left','right','mixed']))
        if i%2:s=replace(s,offsets=tuple(rng.randrange(m) for _ in s.offsets))
        p=Plan(tuple(rng.sample(range(k),k)),tuple(rng.choice([-3,-1,1,3]) for _ in range(k)),
          rng.randrange(k+1),rng.randrange(m),rng.choice(['cross','fold','rotate']),
          rng.choice(['mux','factor','split','clear']),tuple(rng.sample(range(s.ctrl),s.ctrl)))
        g=compile(s,p,bool(i%3))
        stats.update(networks=1,inputs=simulate(s,g,bool(i%3)),wires=prove(s,g,bool(i%3)),
                     gates=g.score()[0])
        g.out[0]^=1
        try:prove(s,g,bool(i%3))
        except ValueError:stats['rejected']+=1
        else:raise ValueError('bad mutation')
    print('PASS',dict(stats),cpu()-t,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=120)
    tests(p.parse_args())

