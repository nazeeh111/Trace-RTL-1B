"""Invent a shared hidden bit of an ALU slice and its mode-dependent code.

Inputs A and B denote the four rows of each bit operation. A program
can emit *any* truth function H_m for each control mode m using one
shared implementation. Three more expressions read AB, AH or BH and
yield propagate, resolve and readout. Different modes can make unrelated
uses of the same intermediate, including a mode-dependent state code.

The search solves a relation. A witness can be disallowed by later
decisions even though all of its projections look admissible.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'invent'))
from capability import (library,index,variable,semantic,apply,raw,sha,require,
                 lru_cache,mask,dataclass,parts,np,C,code as compiler)
from matrix import Mode,outputs,Control,Graph,core,validate,lut,carries
from workloads import invert,Rule,vars_,restore,load
from experiments import (reference,equivalence,cpu,time,json,Counter,db_open,zlib,
          stamp,assign,argparse,unpack,outcome,resource,ports)
import itertools,random,math


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'basis.cpp').read_bytes()+compiler().encode())


WIRES=((0,1),(0,2),(1,2))
ORDERS=tuple(itertools.permutations(range(4)))
SHAPES=tuple(itertools.product(range(3),repeat=3))
SPECS=tuple(x+y for x in SHAPES for y in ORDERS)
STYLES=('free','blank','steady')
ALL=(1<<64)-1


@lru_cache(None)
def transform():
    g=C.CDLL(str(HERE/'_basis.so')).solve
    g.restype=C.c_int
    g.argtypes=[C.c_int]*3+[C.c_void_p]*6
    return g


def targets(t,style):
    zero=(0,0,0)
    if not t.transition and style=='steady':
        # Enter every bit in the same constant state k. Either the
        # transfer copies it, or resolving always returns k. Restricting
        # these cases is sufficient but not necessary for stationarity.
        v=t.emit&15
        require(t.emit==17*v and not t.flag,'passive mode')
        return tuple((65535 if i&2 else 1<<15,(1<<(15*(i&1))) if i&2 else 65535,
                      1<<(v^(15*(i&1)))) for i in range(4))
    def family(r):
        x=list(map(mask,outputs(r)))
        if r.flag and style=='blank':x[2]=1
        if style=='steady' and not r.flag:
            require(r.emit>>4==(15^(r.emit&15)),'non-affine response')
        return tuple(x)
    return (family(t),family(invert(t)) if t.transition else zero,zero,zero)


def present(x):return tuple(i for i in range(16) if x>>i&1)


@lru_cache(100000)
def instructions(allowed,op,h):
    a,b=(10,12,h)[WIRES[op][0]],(10,12,h)[WIRES[op][1]]
    return sum(1<<f for f in range(16) if allowed>>apply(f,a,b)&1)


def low(u):
    require(u!=0,'empty witness')
    return (u&-u).bit_length()-1


@lru_cache(None)
def costs(lib):
    masks=np.array(index(lib),np.uint16)
    return masks,np.array([lib.known[u] for u in masks],np.int32)


class Relation:
    def __init__(self,values,style):
        require(style in STYLES,'contract')
        self.values=tuple(values)
        self.style=style
        distinct=dict.fromkeys(values)
        self.rules=tuple(distinct)
        self.indices=tuple(self.rules.index(t) for t in values)
        require(len(values)>0 and len(values)&(len(values)-1)==0,'control entries')
        self.m=(len(values)-1).bit_length()
        self.spec=tuple(targets(t,style) for t in self.rules)
        self.table=np.array(self.spec,np.uint16)
        self.n=len(self.rules)
        self.ok=tuple(sum(65535<<(16*j) for j,z in enumerate(v) if all(z)) for v in self.spec)

    def solve(self,lib,tasks=SPECS,restrictions=None):
        p=len(tasks)
        config=np.ascontiguousarray(tasks,np.int32)
        require(config.shape==(p,7) and p>0 and 0<self.n<=1024,'configuration')
        allowed=np.full((p,self.n),ALL,np.uint64) if restrictions is None else np.ascontiguousarray(restrictions,np.uint64)
        require(allowed.shape==(p,self.n),'restrictions')
        bank,prices=costs(lib)
        out=np.full((p,4),-1,np.int32)
        witnesses=np.zeros_like(allowed)
        total=transform()(self.n,len(bank),p,*(v.ctypes.data for v in
                                      (self.table,bank,config,allowed,out,witnesses)))
        valid=(out>=0).all(1)
        require(total>=0 and total==int(valid.sum()),'basis search '+str(total))
        values=prices[out].sum(1)
        values[~valid]=10000
        return values,out,witnesses

    def plane(self,idx,hint,leg,wire):
        return instructions(self.spec[idx][hint>>4][leg],wire,hint&15)

    def bind(self,shape,masks,choice):
        table=[]
        for i,entry in enumerate(choice):
            h=entry&15
            require(self.ok[i]>>entry&1 and masks[0]>>h&1,'illegal assignment')
            table.append((h,*(low(self.plane(i,entry,r,w)&masks[r+1])
                               for r,w in enumerate(shape))))
        return tuple(table)

    def program(self,lib,shape,masks,choice):
        data=self.bind(shape,masks,choice)
        args=(variable(0),variable(1))
        def lower(k,operands):
            return lib.lower(tuple(data[i][k] for i in self.indices),self.m,operands)
        h=lower(0,args)
        buf=args+(h,)
        cols=tuple(lower(r+1,(buf[i],buf[j])) for r,(i,j) in enumerate(WIRES[k] for k in shape))
        require(semantic(h,2,self.m)==tuple(choice[k]&15 for k in self.indices),'hidden column')
        return self.check(cols,choice)

    def check(self,cols,choice):
        # Independent operational check at every reachable local state,
        # extended to both states for arithmetic/flag instructions. Check
        # the terminal function with its original state numbering.
        require(len(choice)==self.n,'choices')
        actual=tuple(semantic(x,2,self.m) for x in cols)
        init=[]
        end=[]
        gate=[]
        enable=[]
        for j,t in enumerate(self.values):
            token=choice[self.indices[j]]
            flipped=(token>>4)&1
            p,v,z=(k[j] for k in actual)
            k=t.origin^flipped
            init.append(k)
            stop=invert(t).end if flipped else t.end
            end.append(stop if t.flag else None)
            use=self.style=='steady' or t.emit>>4!=t.emit&15
            enable.append(int(use))
            active=not t.flag or self.style=='blank'
            gate.append(int(active))
            for state in (0,1) if t.transition else (t.origin,):
                prev=state^flipped
                read=(z^(15 if use and prev else 0)) if active else 0
                nxt=(p if prev else 0)|(v&~p)
                if not t.transition and not use:
                    require(read==(t.emit&15),'wrong pointwise mode')
                    continue
                desired=(t.transition>>(4*state))&15 if t.transition else state*15
                require(nxt==(desired^flipped*15),'wrong carry')
                if t.flag:
                    require((stop>>(4*prev))&15==(t.end>>(4*state))&15 and read==0,'bad terminal')
                else:require(read==(t.emit>>(4*state))&15,'wrong bus')
        return Block(tuple(cols),self.style,tuple(init),tuple(end),tuple(gate),tuple(enable),tuple(choice))


@dataclass(frozen=True,slots=True)
class Block:
    cols:tuple
    style:str
    initial:tuple
    terminal:tuple
    gate:tuple
    enable:tuple
    witness:tuple

    def render(self,ctrl,words,tree,policy,extra=None):
        g=ctrl.g
        a,b=words
        p,v,z=ctrl.column(self.cols,words)
        start=ctrl.signal(self.initial)
        active=ctrl.signal(self.gate) if extra is None else ctrl.choose(t*g for t,g in zip(self.gate,extra,strict=True))
        use=ctrl.signal(self.enable)
        c=carries(g,start,p[:-1],v[:-1],tree,'mux',policy)
        ys=[g.AND(active,g.XOR(k,g.AND(use,s))) for k,s in zip(z,c,strict=True)]
        if any(v is not None for v in self.terminal):
            last=ctrl.choose(lut(g,x,(a[-1],b[-1],c[-1])) if x is not None else 0 for x in self.terminal)
            ys[0]=g.OR(ys[0],last)
        return ys

    def graph(self,n,tree,policy=None):
        m=(len(self.initial)-1).bit_length()
        a,b,c=ports(m,n)
        g=Graph(2*n+m)
        ctrl=Control(g,[i*2 for i in c])
        g.out=self.render(ctrl,tuple([2*i for i in row] for row in (a,b)),tree,policy)
        return g.prune()
