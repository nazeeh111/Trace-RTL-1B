"""Classical prefix networks for arbitrary unary transition functions.

Column 0 is the initial state. Column j>=1 is unary function j.
(i,j) composes the functions in the closed interval [i,j]. A cell
(0,j) therefore holds the j-th state. Besides Brent--Kung, Sklansky
and Kogge--Stone constructions, provide zero-deficiency pruning and
chain removal walks inspired by arXiv:2612.35947. These are independent
implementations, not a reproduction of the authors' tool.
"""
from chain import dataclass,require,Counter,lru_cache,math,sha,raw,Path
import itertools,random


def code():return sha(Path(__file__).read_bytes())


@dataclass(frozen=True,slots=True)
class Network:
    n:int
    parts:tuple

    def graph(self):
        # A legal cell (i,j) extends the preceding, shorter suffix
        # at this column by attaching its adjacent left interval.
        require(self.n>=1,'empty chain')
        present={(i,i) for i in range(self.n+1)}
        cuts={}
        latest=list(range(self.n+1))
        for i,j in sorted(self.parts,reverse=True):
            require(0<=i<j<=self.n and (i,j) not in present,'cell conflict')
            k=latest[j]
            if (i,k-1) not in present:
                # Left child may be in the same row. Check after
                # building both child pointers.
                require(k>i,'empty child')
            cuts[i,j]=((i,k-1),(k,j))
            latest[j]=i
            present.add((i,j))
        require(not any(latest),'incomplete prefixes')
        require(all(a in present and b in present for a,b in cuts.values()),'missing left operand')
        return cuts

    def stats(self):
        tree=self.graph()
        depth={(i,i):0 for i in range(self.n+1)}
        fan=Counter()
        for loc in sorted(tree,key=lambda p:(p[1]-p[0],p)):
            a,b=tree[loc]
            depth[loc]=max(depth[a],depth[b])+1
            fan[a]+=1
            fan[b]+=1
        heights=[depth[0,j] for j in range(1,self.n+1)]
        size=len(tree)
        d=max(heights)
        require(size+d>=2*self.n,'size-depth bound')
        return dict(size=size,depth=d,deficiency=size+d-2*self.n,fanout=max(fan.values()),levels=heights)

    def drop(self,cell):
        return network(self.n,(x for x in self.parts if x!=cell))

    def bottom(self):
        hits={}
        for i,j in self.parts:
            if i:hits.setdefault(j,(i,j))
        return tuple(hits.values())


def network(n,extras):
    return Network(n,tuple(sorted({(0,j) for j in range(1,n+1)}|set(extras))))


def tail(n,skip):
    require(0<=2*skip<n,'suffix length')
    r=network(n,((j-1,j) for j in range(n,n-2*skip,-2)))
    s=r.stats()
    require(s['depth']==n-skip and s['deficiency']==0,'tail shape')
    return r


@lru_cache(4096)
def base(n,kind):
    cells=set()
    for j in range(1,n+1):
        d=2
        while d<j+1:
            if kind=='bk':
                if (j+1)%d:break
                i=j+1-d
            elif kind=='ks':i=j+1-d
            elif kind=='sk':
                # Join the complete left half of an aligned block
                # to every nonempty prefix of the right half.
                i=(j//d)*d
                if j-i<d//2:
                    d*=2
                    continue
            elif kind=='linear':break
            else:raise ValueError('seed')
            if i>0:cells.add((i,j))
            d*=2
    r=network(n,cells)
    r.graph()
    return r


def ordered(cells,order,rng=None):
    array=list(cells)
    if order=='random':
        rng.shuffle(array)
        return array
    key={'row':lambda v:v,'col':lambda v:v[::-1],'span':lambda v:(v[1]-v[0],v[1])}[order.lstrip('-')]
    return sorted(array,key=key,reverse=order.startswith('-'))


def first_drop(r,order,rng,delta):
    current=r.stats()
    # Only the smallest nonzero start at each output column can
    # disappear without breaking its longer, nonterminal ancestor.
    for cell in ordered(r.bottom(),order,rng):
        new=r.drop(cell)
        try:changed=new.stats()
        except ValueError:continue
        if changed['depth']-current['depth']==delta:return new


def prune(seed,order='col',rng=None):
    g=seed
    while g.stats()['deficiency']:
        child=first_drop(g,order,rng,0)
        if child is None:break
        g=child
    return g


def path(seed,order='col',rng=None):
    """Walk from a pruned zero-deficiency seed, skipping infeasible seeds."""
    g=prune(seed,order,rng)
    if g.stats()['deficiency']:return
    while g:
        yield g
        g=first_drop(g,order,rng,1)


@lru_cache(96)
def catalogue(n):
    result={}
    seen=set()
    def register(k,v):
        if v.parts not in seen:
            result[k]=v
            seen.add(v.parts)
    for name in ('linear','bk','sk','ks'):register(name,base(n,name))
    for i in range(1,(n+1)//2):register('tail'+str(i),tail(n,i))
    for order in ('col','-col','row','-row','span','-span'):
        for g in path(base(n,'bk'),order):register('walk'+order+str(g.stats()['depth']),g)
    return result


def test():
    counts=Counter()
    for n in range(1,49):
        for name,g in catalogue(n).items():
            st=g.stats()
            counts['networks']+=1
            counts['front']+=int(st['deficiency']==0)
            if name.startswith('walk'):require(st['deficiency']==0,'walk')
        for name in ['sk','ks']:
            require(base(n,name).stats()['depth']==n.bit_length(),'balanced depth')
        for row in path(base(n,'bk')):
            counts['col']+=1
    # Enumerate every triangular incidence matrix for small sizes.
    for n,expected in enumerate(((2,1),(7,2),(43,3),(471,6),(9296,12)),2):
        slots=[(i,j) for j in range(2,n+1) for i in range(1,j)]
        f=v=0
        for bits in range(1<<len(slots)):
            g=network(n,[x for i,x in enumerate(slots) if bits>>i&1])
            try:s=g.stats()
            except ValueError:continue
            f+=int(s['deficiency']==0)
            v+=1
        require((v,f)==expected,'exhaustive validation')
    print('PASS',dict(counts),'widths 3..7 exhaustively counted')


if __name__=='__main__':test()
