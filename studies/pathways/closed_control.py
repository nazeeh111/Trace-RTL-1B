"""Standalone phase-aware cut-cover estimate on a small Forge AIG.

Only Python's standard library, a C++17 compiler and the pinned LIB are
needed. coverage(g) returns estimated area in square micrometres. Call
warm() before measuring many graphs to separate the one-time compiler
and cell parsing costs. This unchecked timing estimate is for ranking.
"""
from pathlib import Path
from functools import lru_cache
from itertools import permutations
import ast,ctypes as C,hashlib,os,re,subprocess,tempfile

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'closed_flow.cpp'
LIBRARY='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
CELLS=set('AND2 AND3 AND4 OR2 OR3 OR4 NAND2 NAND3 NAND4 NOR2 NOR3 NOR4 '
          'AOI21 AOI211 AOI22 OAI21 OAI211 OAI22 MUX2 XOR2 XNOR2'.split())
UNIT=.266


def code():
    return hashlib.sha256(Path(__file__).read_bytes()+SOURCE.read_bytes()+LIBRARY.encode()).hexdigest()


def _truth(expr,names,mask):
    if isinstance(expr,ast.Name):return names[expr.id]
    if isinstance(expr,ast.UnaryOp) and isinstance(expr.op,ast.Invert):
        return _truth(expr.operand,names,mask)^mask
    if isinstance(expr,ast.BinOp):
        a=_truth(expr.left,names,mask)
        b=_truth(expr.right,names,mask)
        if isinstance(expr.op,ast.BitAnd):return a&b
        if isinstance(expr.op,ast.BitOr):return a|b
        if isinstance(expr.op,ast.BitXor):return a^b
    raise ValueError('unsupported cell function')


@lru_cache(1)
def patterns():
    b=Path(os.environ['LIB']).read_bytes()
    if hashlib.sha256(b).hexdigest()!=LIBRARY:raise ValueError('wrong Liberty file')
    prices={}
    inv=None
    seen=set()
    for chunk in b.decode().split('  cell (')[1:]:
        name=chunk.split(')',1)[0]
        key=name.removesuffix('_X1')
        if name!=key+'_X1' or key not in CELLS|{'INV'}:continue
        area=float(re.search(r'\barea\s*:\s*([.0-9]+)',chunk).group(1))
        price=round(area/UNIT)
        if abs(price*UNIT-area)>1.e-6:raise ValueError('unexpected price')
        if key=='INV':
            inv=price
            continue
        seen.add(key)
        expr,=re.findall(r'\bfunction\s*:\s*"([^"]*)"',chunk)
        tree=ast.parse(expr.replace('!','~'),mode='eval').body
        names=sorted({v.id for v in ast.walk(tree) if isinstance(v,ast.Name)})
        d=len(names)
        mask=(1<<(1<<d))-1
        base=(0xaaaa,0xcccc,0xf0f0,0xff00)
        for order in permutations(names):
            for phase in range(1<<d):
                values={k:((base[j]&mask)^(mask if phase>>j&1 else 0)) for j,k in enumerate(order)}
                x=(d,_truth(tree,values,mask),phase)
                prices[x]=min(prices.get(x,1000),price)
    if inv is None or seen!=CELLS:raise ValueError('incomplete Liberty file')
    return sorted((*k,v) for k,v in prices.items()),inv


def ints(xs):
    return (C.c_int*len(xs))(*xs)


@lru_cache(1)
def warm():
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'control.so'
        subprocess.run(['g++','-O3','-fPIC','-shared','-std=c++17','-fno-fast-math',
                        str(SOURCE),'-o',str(so)],check=True)
        lib=C.CDLL(str(so))
    ptr=C.POINTER(C.c_int)
    lib.laneprices.argtypes=[C.c_int,C.c_int,ptr]+[C.c_int]*4+[ptr]*4
    lib.laneprices.restype=C.c_int
    data,inv=patterns()
    return lib,ints([z for x in data for z in x]),len(data),inv


def coverage(g,passes=5):
    """Return the best area found after deterministic fanout refinement."""
    m=len(g.gates)-1
    if not 2<=g.n<=m<=528 or not 1<=len(g.out)<=16 or not 1<=passes<=32:
        raise ValueError('AIG size')
    pins=list(dict.fromkeys(int(r) for r in g.out if r>1))
    if any(not 0<=r<2*(m+1) for r in g.out):raise ValueError('output literal')
    if not pins:return 0.
    data=[1,0,0]*g.n
    for i,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        if not (2<=a<2*i and 2<=b<2*i and a>>1!=b>>1):raise ValueError('noncanonical fanin')
        data.extend((1,int(a),int(b)))
    lib,bank,count,inv=warm()
    cert=(C.c_int*(m*12))()
    summary=(C.c_int*passes)()
    bill=lib.laneprices(count,inv,bank,m,g.n,len(pins),passes,ints(data),ints(pins),cert,summary)
    if bill<0 or bill!=min(summary):raise ValueError('invalid choice')
    return round(bill*UNIT,6)
