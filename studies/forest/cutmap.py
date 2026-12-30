"""Map 2..4-input cuts to pinned minimum-drive combinational cells.

The signed cut-cover comparator uses genuine X1 functions and areas.
Its score assumes independent leaf values, free ties, and no electrical
repair. Use full implementation and equivalence checks for acceptance.
"""
from polarity import Path,HERE,C,np,check,sha,cpu,lru_cache,cost,Solution
from collect import LIB_HASH,areas
from terminals import freeze,argparse,Counter
from itertools import combinations,permutations
import ast,os,re,random

SELECT={'AND2','AND3','AND4','OR2','OR3','OR4','NAND2','NAND3','NAND4','NOR2',
        'NOR3','NOR4','AOI21','AOI211','AOI22','OAI21','OAI211','OAI22',
        'MUX2','XOR2','XNOR2'}


def code():
    return sha((HERE/'cutmap.cpp').read_bytes()+Path(__file__).read_bytes()+LIB_HASH.encode())


def logic(node,v):
    if isinstance(node,ast.Name):return v[node.id]
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Invert):return 1^logic(node.operand,v)
    if isinstance(node,ast.BinOp):
        a,b=logic(node.left,v),logic(node.right,v)
        if isinstance(node.op,ast.BitOr):return a|b
        if isinstance(node.op,ast.BitXor):return a^b
        if isinstance(node.op,ast.BitAnd):return a&b
    raise ValueError('unsupported cell expression')


def table(fn,order,phase):
    d=len(order)
    return sum(logic(fn,{pin:(i^phase)>>j&1 for j,pin in enumerate(order)})<<i for i in range(1<<d))


@lru_cache(1)
def matches():
    prices=areas()
    data=Path(os.environ['LIB']).read_bytes()
    check(sha(data)==LIB_HASH,'unknown library')
    def units(k):
        v=prices[k]/.266
        check(abs(v-round(v))<1.e-6,'price quantization')
        return round(v)
    keys={}
    used=set()
    for block in re.split(r'  cell \(',data.decode())[1:]:
        name=block.split(')')[0]
        cell=name.removesuffix('_X1')
        if cell not in SELECT or name!=cell+'_X1':continue
        used.add(cell)
        fn,=re.findall(r'\bfunction\s+: "([^"]*)"',block)
        expr=ast.parse(fn.replace('!','~'),mode='eval').body
        pins=sorted({v.id for v in ast.walk(expr) if isinstance(v,ast.Name)})
        d=len(pins)
        check(2<=d<=4,'cell fan-in')
        for order in permutations(pins):
            for ph in range(1<<d):
                ix=d,table(expr,order,ph),ph
                keys[ix]=min(keys.get(ix,1000),units(name))
    check(used==SELECT,'library coverage')
    return np.array([(*k,v) for k,v in sorted(keys.items())],np.int32),units('INV_X1')


@lru_cache(1)
def native():
    dll=C.CDLL(str(HERE/'_cutmap.so'))
    buf=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    dll.cover4.argtypes=[C.c_int]*5+[buf]*3
    dll.cover4.restype=C.c_int
    return dll


def mapcuts(items,copies=4,cap=4):
    b=len(items)
    result=np.zeros((b,3),np.int32)
    if not b:return result
    check(0<b<=262144 and 2<=cap<=4 and 1<=copies<=64,'size')
    data=np.zeros((b,34),np.int32)
    for j,(n,z) in enumerate(items):
        msg=[n,len(z.gates),*z.roots,*(v for g in z.gates for v in g)]
        check(2<=n<=10 and len(z.roots)==2 and len(msg)==4+3*len(z.gates)<=34 and
            all(type(v)==int and -2<=v<=64 for v in msg),'program shape')
        data[j,:len(msg)]=msg
    library,inv=matches()
    check(native().cover4(b,cap,copies,inv,len(library),library,data,result)==1,'mapping')
    return result


def reference(n,z,copies,cap):
    # Independent slow check. Instead of merging fanin cuts, enumerate
    # every small subset of earlier signals. Recursively evaluate a
    # target over all assignments, failing if an input has no boundary.
    lib,inv=matches()
    lookup={}
    for d,f,phase,price in lib.tolist():lookup.setdefault((d,f),[]).append((phase,price))
    weight=[copies,copies]+[1]*(n-2)
    rules={}
    def evaluate(y,values):
        if y in values:return values[y]
        if y<n:raise KeyError(y)
        i,j,k=z.gates[y-n]
        a=evaluate(i,values)
        b=evaluate(j,values)
        return a^b if k==4 else (a^(k&1))&(b^(k>>1))
    for y,(a,b,k) in enumerate(z.gates,n):
        weight.append(max(weight[a],weight[b]))
        rules[y]=[]
        for d in range(2,min(cap,y)+1):
            for cut in combinations(range(y),d):
                mask=(1<<(1<<d))-1
                try:
                    tt=sum(evaluate(y,{v:i>>j&1 for j,v in enumerate(cut)})<<i for i in range(1<<d))
                except KeyError:continue
                for s in (0,1):
                    for ph,c in lookup.get((d,tt^(s*mask)),()):
                        parents=frozenset(v*2+((ph>>j)&1) for j,v in enumerate(cut))
                        rules[y].append((s,c,parents))
    # Forward propagation of all costs over an explicit frontier.
    active={frozenset(q for q in z.roots if q>=0):0}
    for y in reversed(range(n,n+len(z.gates))):
        fresh={}
        for required,spent in active.items():
            pair={2*y,2*y+1}
            if not pair & required:
                fresh[required]=min(fresh.get(required,10**6),spent)
                continue
            for phase,price,parents in rules[y]:
                charge=spent+weight[y]*(price+inv*(2*y+1-phase in required))
                need=(required-pair)|parents
                fresh[need]=min(fresh.get(need,10**6),charge)
        active=fresh
    return min(v+sum(weight[i//2]*inv for i in q if i%2) for q,v in active.items())


def test():
    freeze()
    t=cpu()
    rng=random.Random(67821)
    bank=[]
    for j in range(1400):
        n=rng.randrange(2,6 if j<108 else 11)
        length=rng.randrange(0,5 if j<108 else 11)
        gates=[]
        for i in range(n,n+length):
            a,b=sorted(rng.sample(range(i),2))
            gates.append((a,b,rng.randrange(5)))
        roots=(rng.randrange(-2,2*(n+length)),2*(n+length-1)+(j&1))
        z=Solution(tuple(gates),roots).prune(n)
        bank.append((n,z))
    counts=Counter()
    for width in (1,4):
        prior=cost(bank,width)
        for cap in (2,3,4):
            x=mapcuts(bank,width,cap)
            check((x[:,0]<=prior).all(),'dominated by narrower mapping')
            counts.update(better=int((x[:,0]<prior).sum()),total=len(x),states=int(x[:,1].sum()))
            for (n,z),price in zip(bank[:108],x[:108,0],strict=True):
                check(reference(n,z,width,cap)==price,'combinatorial cover disagreement')
                counts.update(repeated=1)
            prior=x[:,0]
    # AOI21 and 4-way AND demonstrate cut discovery and polarity.
    for plan,expected in [(Solution(((0,1,0),(2,3,3)),(8,-2)),4),
            (Solution(((0,1,0),(0,1,4)),(4,6)),10)]:
        n=3 if expected==4 else 2
        check(mapcuts([(n,plan)],1,4)[0,0]==expected,'known cell price')
    v=Solution(((0,1,0),(2,3,0),(4,5,0)),(12,-2))
    check(mapcuts([(4,v)],1,4)[0,0]==6,'AND4')
    print('library',len(matches()[0]),dict(counts),round(cpu()-t,6),flush=True)


if __name__=='__main__':test()

