"""Generate codes for a cut of a Boolean response table.

A pair of masks requests two new wires, each defined on its own side
of the split. Codes need not be binary, minimal or disjoint. A product
term can also omit one side entirely. This is a finite chart for
learning, not a complete enumeration of all Boolean realizations.
"""
from partition import sha,Path,code as bdd,require,lru_cache
from itertools import combinations


def code():return sha(Path(__file__).read_bytes()+bdd().encode())


def bits(x):
    while x:
        y=x&-x
        yield y.bit_length()-1
        x^=y


def transpose(rows,n):
    return tuple(sum((x>>j&1)<<i for i,x in enumerate(rows)) for j in range(n))


def products(rows,x):
    a=-1
    for i in bits(x):a&=rows[i]
    return a


def factor(m,n,x,y):
    return sum(y<<(i*n) for i in bits(x))


def encode(rows,n):return sum(r<<(i*n) for i,r in enumerate(rows))


def combine(m,n,op,terms):
    value=0
    for a,b in terms:
        require(0<a<1<<m and 0<b<1<<n,'code masks')
        term=factor(m,n,a,b)
        if op=='or':value|=term
        elif op=='xor':value^=term
        else:raise ValueError('operator')
    return value


def span(rows):
    """One XOR basis and coordinates in that basis."""
    vectors=[]
    coords={0:0}
    for row in rows:
        if row in coords:continue
        k=len(vectors)
        coords.update({u^row:v|(1<<k) for u,v in coords.items()})
        vectors.append(row)
    return tuple(vectors),coords


def parity(rows):
    # Up to rank three try independent changes of coordinates even
    # if no observed row is a basis element. Build exact coordinates
    # for the other side as well.
    vectors,coords=span(rows)
    d=len(vectors)
    yield tuple(zip(transpose(tuple(coords[q] for q in rows),d),vectors))
    if d<2 or d>3:return
    for basis in combinations(sorted(coords.keys()-{0}),d):
        if basis==vectors:continue
        _,c=span(basis)
        if len(c)!=1<<d:continue
        yield tuple(zip(transpose(tuple(c[q] for q in rows),d),basis))


def rectangles(rows,n,cap):
    m=len(rows)
    need=encode(rows,n)
    inv=transpose(rows,n)
    pairs={}
    by_cell=[[] for _ in range(m*n)]
    for x in range(1,1<<m):
        y=products(rows,x)
        if not y or products(inv,y)!=x:continue
        cells=factor(m,n,x,y)
        k=x,y
        pairs[k]=cells
        for i in bits(cells):by_cell[i].append(k)
    for items in by_cell:items.sort(key=lambda k:-pairs[k].bit_count())
    found={}
    limit=min(m,n,5)
    calls=0
    def visit(todo,terms,forbidden):
        nonlocal calls
        calls+=1
        if calls>max(40,10*cap) or len(found)>=cap:return
        if not todo:
            if any(not pairs[k]&~union(pairs[j] for j in terms if j!=k) for k in terms):return
            found[tuple(sorted(terms))]=True
            return
        if len(terms)>=limit:return
        pivot=min(bits(todo),key=lambda i:len(by_cell[i]))
        used=set(forbidden)
        for k in by_cell[pivot]:
            if k in used:continue
            visit(todo&~pairs[k],terms+(k,),used)
            used.add(k)
    visit(need,(),set())
    return list(found)


def union(items):
    result=0
    for x in items:result|=x
    return result


def shrink(terms,m,n):
    """Price the freedom on multiply covered assignments explicitly."""
    cover=[factor(m,n,a,b) for a,b in terms]
    for j,(a,b) in enumerate(terms):
        required=cover[j]&~union(cover[:j]+cover[j+1:])
        if not required:continue
        ra=sum(1<<i for i in bits(a) if (required>>(i*n))&b)
        rb=union(b&(required>>(i*n)) for i in bits(a))
        for t in sorted({(ra,b),(a,rb),(ra,rb)}-{(a,b)}):
            yield terms[:j]+(t,)+terms[j+1:]


@lru_cache(8192)
def recipes(rows,n,profile='broad'):
    m=len(rows)
    require(2<=m<=8 and 2<=n<=8 and profile in ('narrow','broad','free'),'cut size')
    target=encode(rows,n)
    values={}
    for invert in (0,1):
        matrix=tuple(x^((1<<n)-1) if invert else x for x in rows)
        inv=transpose(matrix,n)
        def add(op,terms,source):
            t=tuple(sorted(terms))
            require(t and combine(m,n,op,t)==(target^((1<<(m*n))-1) if invert else target),
                    'incorrect code')
            if len(t)==1:op='or'
            values.setdefault((invert,op,t),source)
        add('or',((1<<i,x) for i,x in enumerate(matrix) if x),'row')
        add('or',((x,1<<j) for j,x in enumerate(inv) if x),'column')
        # A narrow chart still includes the essential one-gate XOR.
        for term in parity(matrix):
            if profile=='narrow' and (m,n)!=(2,2):break
            add('xor',term,'span')
        if profile!='narrow':
            for t in rectangles(matrix,n,12 if profile=='broad' else 48):
                add('or',t,'maximal')
                for z in shrink(t,m,n):add('or',z,'recode')
    return tuple((*key,source) for key,source in values.items())

