"""Factor exact residual responses across a boundary of the input order.

Objects are reduced ordered BDDs with complemented edges. This is a
bounded construction tool and a differential oracle, never the final
acceptance check. Every input can independently be either zero or one.
"""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'forge'
sys.path.append(str(ROOT/'agent'))
from graph import Graph


def sha(data):return hashlib.sha256(data).hexdigest()
def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def code():return sha(Path(__file__).read_bytes()+(ROOT/'agent'/'graph.py').read_bytes())


def require(ok,msg):
    if not ok:raise ValueError(msg)


@dataclass(frozen=True)
class Grid:
    left:tuple
    right:tuple
    rows:tuple

    @property
    def m(self):return len(self.left)

    @property
    def n(self):return len(self.right)


class Universe:
    """Variable indices are one based externally. Ranks start with zero."""
    def __init__(self,order,cap=120000):
        self.order=tuple(order)
        self.n=n=len(order)
        require(1<=n<=256 and sorted(order)==list(range(1,n+1)),'variable order')
        self.cap=cap
        self.unique={}
        self.cache={}
        self.nodes=[(n,0,0)]
        self.dep=[0]
        self.pins=[0]*(n+1)
        for i,p in enumerate(order):self.pins[p]=self.node(i,0,1)

    def node(self,var,a,b):
        if a==b:return a
        require(0<=var<min(self.nodes[a>>1][0],self.nodes[b>>1][0]),'rank order')
        neg=a&1
        key=(var,a^neg,b^neg)
        val=self.unique.get(key)
        if val is None:
            size=len(self.nodes)
            require(size<self.cap,'decision node cap')
            val=self.unique[key]=size<<1
            self.nodes.append(key)
            self.dep.append((1<<var)|self.dep[a>>1]|self.dep[b>>1])
        return val^neg

    def split(self,lit):
        v,a,b=self.nodes[lit>>1]
        return v,a^(lit&1),b^(lit&1)

    def AND(self,x,y):
        if x>y:x,y=y,x
        if x==0 or (x^1)==y:return 0
        if x==1 or x==y:return y
        tag=x,y
        saved=self.cache.get(tag)
        if saved is not None:return saved
        i,a,b=self.split(x)
        j,c,d=self.split(y)
        if j<i:a=b=x
        if i<j:c=d=y
        z=self.node(min(i,j),self.AND(a,c),self.AND(b,d))
        require(len(self.cache)<self.cap*4,'operation cap')
        self.cache[tag]=z
        return z

    def OR(self,a,b):return 1^self.AND(1^a,1^b)

    def MUX(self,s,a,b):return self.OR(self.AND(s^1,a),self.AND(s,b))

    def XOR(self,a,b):return self.MUX(a,b,1^b)

    def ANY(self,values):
        result=0
        for v in values:result=self.OR(result,v)
        return result

    def load(self,g):
        require(g.n==self.n,'interface changed')
        values=self.pins.copy()
        def value(x):
            require(type(x)==int and 0<=x<2*len(values),'wire')
            return values[x>>1]^(x&1)
        for a,b in g.gates[g.n+1:]:values.append(self.AND(value(a),value(b)))
        return tuple(map(value,g.out))

    def cut(self,x,pos,limit=8):
        """Return two exhaustive partitions and the Boolean relation.

        Map all assignments on the left to their residual function. An
        assignment on the right selects one column of all responses.
        Every combination of a left class and a right class is feasible.
        """
        wide=self.dep[x>>1]
        require(wide>>pos and wide&((1<<pos)-1) and 2<=limit<=32,'empty partition')
        leaves={}
        sub=set()
        def walk(q):
            if q in sub:return
            var,a,b=self.split(q)
            if var>=pos:
                leaves.setdefault(q,len(leaves))
                require(len(leaves)<=limit,'residual width')
                return
            sub.add(q)
            walk(a)
            walk(b)
        walk(x)
        left=[]
        for k in leaves:
            memo={j:int(j==k) for j in leaves}
            def detect(q):
                if q not in memo:
                    v,a,b=self.split(q)
                    memo[q]=self.node(v,detect(a),detect(b))
                return memo[q]
            left.append(detect(x))
        classes={0:1}
        for i,lit in enumerate(leaves):
            split={}
            for tag,pred in classes.items():
                for bit in (0,1):
                    term=self.AND(pred,lit^1^bit)
                    if term:split[tag|(bit<<i)]=term
            classes=split
            require(len(classes)<=limit,'response width')
        rows=tuple(sum(((z>>i)&1)<<j for j,z in enumerate(classes)) for i in range(len(left)))
        grid=Grid(tuple(left),tuple(classes.values()),rows)
        require(2<=grid.m<=limit and 2<=grid.n<=limit,'degenerate partition')
        return grid

    def confirm(self,x,grid,pos):
        for part,bound in ((grid.left,lambda d:d>>pos==0),(grid.right,lambda d:d&(2**pos-1)==0)):
            occupied=0
            for q in part:
                require(q>1 and not self.AND(occupied,q) and bound(self.dep[q>>1]),'overlap or support')
                occupied=self.OR(occupied,q)
            require(occupied==1,'uncovered class')
        got=self.ANY(self.AND(flag,self.ANY(v for j,v in enumerate(grid.right) if mask>>j&1))
                     for flag,mask in zip(grid.left,grid.rows,strict=True))
        require(x==got,'partition mismatch')

