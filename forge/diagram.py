"""Bounded, exhaustive combinational equivalence by reduced ordered BDDs.

This checker consumes symbol-preserving binary AIGER. No latches, constraints,
outputs omitted from the miter, don't-cares or inferred environments.
A resource limit is inconclusive, never a proof.
"""
from pathlib import Path
from io import BytesIO
import re,hashlib

def literal(f,bound):
    x=f.readline(100)
    if not re.fullmatch(rb"\d+\n",x) or int(x)>bound:raise ValueError("output literal")
    return int(x)

def delta(f):
    x=0
    for shift in range(0,35,7):
        b=f.read(1)[0]
        x|=(b&127)<<shift
        if b<128:return x
    raise ValueError('bad delta')

def parse(data):
    f=BytesIO(data)
    h=f.readline(128).split()
    if len(h)!=6 or h[0]!=b'aig' or not all(k.isdigit() for k in h[1:]):
        raise ValueError('basic binary AIGER only')
    m,n,l,o,a=map(int,h[1:])
    if l or m!=n+a or not 0<n<=400 or not 0<o<=8192 or a>500000:
        raise ValueError('unsupported AIGER size or state')
    out=[literal(f,2*m+1) for _ in range(o)]
    gates=[]
    for k in range(n+1,m+1):
        j=2*k-delta(f)
        i=j-delta(f)
        if not 0<=i<=j<2*k:raise ValueError('non-DAG')
        gates.append((i,j))
    names={b'i':[None]*n,b'o':[None]*o}
    for line in f:
        if line==b'c\n':break
        mo=re.fullmatch(rb'([io])(\d+) ([A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])?)\n',line)
        if mo is None:raise ValueError('bad symbol')
        kind,idx,val=mo.groups()
        if names[kind][int(idx)] is not None:raise ValueError('duplicate symbol')
        names[kind][int(idx)]=val.decode('ascii')
    ports=set(names[b'i']+names[b'o'])
    if None in ports or len(ports)!=n+o:raise ValueError('incomplete or ambiguous symbols')
    return names[b'i'],dict(zip(names[b'o'],out)),gates

class BDD:
    def __init__(self,order,limit):
        self.order=order
        self.limit=limit
        self.nodes=[(len(order),0,0)]
        self.unique={}
        self.cache={}
        self.inputs={s:self.mk(i,0,1) for i,s in enumerate(order)}

    def mk(self,level,low,high):
        if low==high:return low
        inv=low&1
        key=(level,low^inv,high^inv)
        idx=self.unique.get(key)
        if idx is None:
            if len(self.nodes)>=self.limit:raise OverflowError('BDD node bound')
            idx=2*len(self.nodes)
            self.nodes.append(key)
            self.unique[key]=idx
        return idx^inv

    def split(self,x,i):
        level,l,h=self.nodes[x>>1]
        return (l^(x&1),h^(x&1)) if level==i else (x,x)

    def AND(self,x,y):
        if x>y:x,y=y,x
        if x==0 or x^y==1:return 0
        if x==1 or x==y:return y
        key=(x<<32)|y
        old=self.cache.get(key)
        if old is not None:return old
        k=min(self.nodes[x>>1][0],self.nodes[y>>1][0])
        xl,xh=self.split(x,k)
        yl,yh=self.split(y,k)
        res=self.mk(k,self.AND(xl,yl),self.AND(xh,yh))
        if len(self.cache)>=2*self.limit:raise OverflowError('BDD apply bound')
        self.cache[key]=res
        return res

    def witness(self,x,y):
        assignment=dict.fromkeys(self.order,0)
        while max(x,y)>1:
            k=min(self.nodes[x>>1][0],self.nodes[y>>1][0])
            xl,xh=self.split(x,k)
            yl,yh=self.split(y,k)
            if xl!=yl:x,y=xl,yl
            else:
                x,y=xh,yh
                assignment[self.order[k]]=1
        if x==y:raise ArithmeticError('invalid witness')
        return assignment

    def eval(self,graph):
        pi,po,gates=graph
        if set(pi)!=set(self.order):raise ValueError('different primary inputs')
        vals=[0]+[self.inputs[s] for s in pi]
        def val(x):return vals[x>>1]^(x&1)
        for l,r in gates:vals.append(self.AND(val(l),val(r)))
        return {s:val(x) for s,x in po.items()}

def evaluate(graph,assignment):
    pi,po,gates=graph
    vals=[0]+[assignment[s] for s in pi]
    def val(x):return vals[x>>1]^(x&1)
    for l,r in gates:vals.append(val(l)&val(r))
    return {s:val(x) for s,x in po.items()}

def check(paths,limit=1000000):
    paths=list(map(Path,paths))
    if len(paths)<2:raise ValueError('at least two networks required')
    info=[]
    for i,path in enumerate(paths):
        data=path.read_bytes()
        graph=parse(data)
        if i==0:
            ref=graph
            b=BDD(graph[0],limit)
        results=b.eval(graph)
        info.append(dict(file=path.name,sha256=hashlib.sha256(data).hexdigest(),
                         gates=len(graph[-1]),nodes=len(b.nodes),apply=len(b.cache)))
        if i==0:roots=results
        if set(results)!=set(roots):raise ValueError('different primary outputs')
        for s,v in roots.items():
            if v==results[s]:continue
            w=b.witness(v,results[s])
            if evaluate(ref,w)[s]==evaluate(graph,w)[s]:raise ArithmeticError('witness mismatch')
            return dict(proved=False,output=s,counterexample=w,networks=info)
    return dict(proved=True,networks=info,order=b.order,roots=roots,assignments=1<<len(b.order))


def fast(paths,limit=4000000,order=None):
    """Repeat the proof with the bounded C++ checker."""
    import ctypes as ct
    from array import array
    paths=list(map(Path,paths))
    if not 2<=len(paths)<=32 or not 0<limit<=8388608:raise ValueError('check limits')
    stream=array('I')
    graphs=[];info=[]
    for path in paths:
        data=path.read_bytes()
        graph=parse(data)
        pi,po,terms=graph
        if not graphs:
            if order is None:order=pi
            outputs=list(po)
            index={name:i for i,name in enumerate(order)}
        if set(pi)!=set(order) or len(order)!=len(pi) or set(po)!=set(outputs):
            raise ValueError('port mismatch')
        graphs.append(graph)
        stream.append(len(terms))
        stream.extend(index[s] for s in pi)
        for pair in terms:stream.extend(pair)
        stream.extend(po[s] for s in outputs)
        info.append(dict(file=path.name,sha256=hashlib.sha256(data).hexdigest(),gates=len(terms)))
    if stream.itemsize!=4:raise ValueError('native word width')
    n,m,num=len(order),len(outputs),len(paths)
    u=ct.c_uint32
    lib=ct.CDLL(str(Path(__file__).with_name('libdiagram.so').resolve()))
    lib.prove.argtypes=[u,u,u,u,ct.POINTER(u),u]+[ct.POINTER(u)]*3
    lib.prove.restype=ct.c_int
    roots=(u*m)()
    stats=(u*(num*2))()
    cex=(u*n)()
    code=lib.prove(n,m,num,limit,(u*len(stream)).from_buffer(stream),len(stream),roots,stats,cex)
    if code<0:raise OverflowError('BDD check inconclusive '+str(code))
    for i,row in enumerate(info):row.update(nodes=stats[i*2],steps=stats[i*2+1])
    if code>0:
        i,j=divmod(code,m)
        w=dict(zip(order,cex))
        s=outputs[j]
        if evaluate(graphs[0],w)[s]==evaluate(graphs[i],w)[s]:raise ArithmeticError('bad witness')
        return dict(proved=False,mismatch=paths[i].name,output=s,counterexample=w,networks=info[:i+1])
    return dict(proved=True,networks=info,order=order,roots=dict(zip(outputs,roots)),assignments=1<<n)
