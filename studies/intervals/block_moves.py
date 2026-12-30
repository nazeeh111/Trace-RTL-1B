"""Move several consumers of a shared carry subtree together.

For each Sklansky block we may shift the common starting point of the
suffixes to the right, leaving a short ripple at the beginning. The
original Sklansky circuit is reproduced exactly at zero shift. Switching
a subset of the consumers can demand both the old and new structures.
A complete switch releases the old structure.

The two complementary interventions are chosen entirely by interval
incidence, before any cell mapping. They are sets of simultaneous edits,
so this experiment makes no claim of single-edge local optimality.
"""
from collect_spans import (
    Path, base, require, sha, dataclass, lru_cache, code as prior,
)


def code():
    return sha(Path(__file__).read_bytes()+prior().encode())


@lru_cache(None)
def groups(n):
    require(2 <= n <= 31, 'supported number of carry decisions')
    return tuple((i, min(n+1, 2*i)) for i in (1,2,4,8,16) if i<=n)


def cut(i, j):
    require(0 < i < j, 'suffix interval')
    return i + (1 << ((j-i).bit_length()-1)) - 1


@lru_cache(None)
def bundle(i, j):
    if i==j:
        return frozenset()
    m = cut(i, j)
    return frozenset([(i,j)]) | bundle(i, m) | bundle(m+1, j)


@dataclass(frozen=True)
class Prefix:
    jump: tuple

    @property
    def n(self):
        return len(self.jump)

    def graph(self):
        cells = {}
        def visit(i, j):
            if i==j or (i,j) in cells:
                return
            k = j-self.jump[j-1] if i==0 else cut(i,j)
            require(0 <= i <= k < j <= self.n, 'noncausal prefix')
            cells[i,j] = (i,k), (k+1,j)
            visit(i,k)
            visit(k+1,j)
        for j in range(1,self.n+1):
            visit(0,j)
        return cells

    def inventory(self):
        return frozenset().union(*(bundle(j-d+1, j) for j,d in enumerate(self.jump, 1)))

    def description(self):
        g = self.graph()
        depth = {(j,j):0 for j in range(self.n+1)}
        for t in sorted(g, key=lambda r:r[1]-r[0]):
            a,b = g[t]
            depth[t] = 1+max(depth[a],depth[b])
        used = self.inventory()
        require(used == {t for t in g if t[0] != 0}, 'inconsistent inventory')
        return dict(resources=len(used), reuse=sum(self.jump)-self.n-len(used),
                    depth=max(depth.values()))


@lru_cache(None)
def classical(n, name):
    net = base(n, name)
    g = net.graph()
    tree = Prefix(tuple(j-g[0,j][0][1] for j in range(1,n+1)))
    require(tree.graph()==g, 'base topology changed')
    return tree


def shift(size, amount):
    require(0 <= amount < size, 'block offset')
    return tuple(max(1,j-amount) for j in range(1,size+1))


def program(n, shifts):
    return Prefix(sum((shift(stop-start, m) for (start,stop),m
                       in zip(groups(n), shifts, strict=True)), ()))


def canonical(n):
    return tuple(3 if stop-start==16 else int(stop-start>=4) for start,stop in groups(n))


@lru_cache(None)
def partition(size, amount):
    """Maximize the smaller inventory after either partial switch.

    There are at most 15 changed consumers, with identical results when
    all labels are exchanged. A bit per interval makes the enumeration
    inexpensive. No predicted or measured area is used to choose sides.
    """
    old, new = shift(size,0), shift(size,amount)
    if old == new:
        return old, new
    def bits(j,d):
        return sum(1 << ((a-1)*size+b-1) for a,b in bundle(j-d+1, j))
    rows = [(0,0,0)]
    for j, (d,e) in enumerate(zip(old,new,strict=True), 1):
        u,v = bits(j,d), bits(j,e)
        keep = [(x|u, y|v, mask) for x,y,mask in rows]
        if u!=v and j!=2:
            keep.extend((x|v,y|u,mask|(1<<(j-1))) for x,y,mask in rows)
        rows = keep
    def goal(row):
        x,y,mask = row
        a,b = x.bit_count(), y.bit_count()
        return min(a,b), max(a,b), -abs(2*mask.bit_count()-(size-1)), -mask
    mask = max(rows, key=goal)[2]
    a,b = zip(*((y,x) if (mask>>j)&1 else (x,y) for j,(x,y) in enumerate(zip(old,new))))
    return a,b


def four(n, offsets):
    """Return the original, the two partial switches and their union."""
    a = b = ()
    for (start,stop), delta in zip(groups(n), offsets, strict=True):
        x,y = partition(stop-start,delta)
        # Alternate the larger partial inventory to balance equal blocks.
        def imbalance(u,v):
            return abs(len(Prefix(a+u).inventory())-len(Prefix(b+v).inventory()))
        if imbalance(y,x) < imbalance(x,y):
            x,y = y,x
        a,b = a+x,b+y
    old = classical(n,'sk')
    new = program(n,offsets)
    for values in zip(old.jump,new.jump,a,b,strict=True):
        before,after,u,v = values
        require(sorted((before,after))==sorted((u,v)), 'noncomplementary changes')
    return dict(root=old, left=Prefix(a), right=Prefix(b), both=new)


def check():
    for n in (11,15,23,31):
        for name in ('linear','bk','sk'):
            classical(n,name).description()
        require(program(n, (0,)*len(groups(n)))==classical(n,'sk'), 'zero shift')
        require(program(n, tuple(b-a-1 for a,b in groups(n)))==classical(n,'linear'),
                'maximal shift')
        cases = four(n,canonical(n))
        counts = [len(t.graph()) for t in cases.values()]
        require(counts[-1]<counts[0]<=min(counts[1:3]), 'bad collision')
        print(n+1, list(canonical(n)), counts, [t.description()['depth'] for t in cases.values()])


if __name__ == '__main__':
    check()
