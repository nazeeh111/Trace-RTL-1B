"""Native differentiation and interventions on a packed acyclic chart."""
from fabric import code as fabric,Path,require,raw,sha,Counter,lru_cache
import ctypes as C
from dataclasses import dataclass
import numpy as np
import io,zlib,math

HERE=Path(__file__).resolve().parent


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'recourse.cpp').read_bytes()+fabric().encode())


def ints(v):return np.ascontiguousarray(v,dtype=np.int32)


def ptr(lengths):
    return np.insert(np.cumsum(lengths,dtype=np.int32),0,0)


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_recourse.so'))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    pre=[C.c_int]*3+[i]*4
    lib.demand.argtypes=pre+[d]*5
    lib.demand.restype=C.c_int
    lib.explore.argtypes=pre+[i]*3+[C.c_int]*3+[C.c_double]+[i]*3
    lib.explore.restype=C.c_int
    return lib


@dataclass
class Flow:
    cols:np.ndarray
    rows:np.ndarray
    dep:np.ndarray
    out:np.ndarray
    local:np.ndarray
    delay:np.ndarray

    @property
    def n(self):return len(self.out)

    @property
    def m(self):return len(self.local)

    def validate(self):
        cols,rows,dep,out,local,delay=vars(self).values()
        require(0<self.n<=200000 and 0<self.m<=2000000,'chart bounds')
        for a in vars(self).values():
            require(a.dtype==np.int32 and a.flags.c_contiguous and a.ndim==1,'storage')
        require(len(cols)==self.n+1 and len(rows)==self.m+1 and len(delay)==self.m and
                cols[0]==rows[0]==0 and cols[-1]==self.m and rows[-1]==len(dep),'index')
        require(((out==0)|(out==1)).all() and out.sum()>0 and
                (local>0).all() and (local<200).all() and (delay>0).all() and (delay<32).all(),'objective')
        require((np.diff(cols)>0).all() and (np.diff(rows)>=0).all(),'offsets')
        return self

    def args(self):
        self.validate()
        return self.n,self.m,len(self.dep),self.cols,self.rows,self.dep,self.out

    def level(self):
        return np.repeat(np.arange(self.n,dtype=np.int32),np.diff(self.cols))

    def plan(self,indices):
        chosen=ints(indices)
        require(chosen.shape==(self.n,) and (self.cols[:-1]<=chosen).all() and
                (chosen<self.cols[1:]).all(),'invalid program')
        return (chosen-self.cols[:-1]).tolist()

    def demand(self,p,cost=None):
        p=np.ascontiguousarray(p,np.float64)
        if cost is None:cost=self.local
        charge=np.ascontiguousarray(cost,np.float64)
        require(p.shape==charge.shape==(self.m,),'probability shape')
        gradient=np.empty(self.m,np.float64)
        used=np.empty(self.n,np.float64)
        obj=np.zeros(1,np.float64)
        status=native().demand(*self.args(),charge,p,used,gradient,obj)
        require(status==0,'demand failed '+str(status))
        return float(obj[0]),used,gradient

    def explore(self,plan,steps=0,price=0.,limit=30000,seed=0):
        choose=ints(plan)
        self.plan(choose)
        require(0<=steps<=128 and (steps+1)*self.m<=8000000 and
                0<limit<=30000000 and math.isfinite(price),'intervention cap')
        meta=np.empty((steps+1,5),np.int32)
        traces=np.empty((steps+1,self.n),np.int32)
        prices=np.empty((steps+1,self.m,2),np.int32)
        count=native().explore(*self.args(),self.local,self.delay,choose,steps,limit,seed,price,
                               meta,traces,prices)
        require(0<count<=steps+1,'explore failed')
        return meta[:count],traces[:count],prices[:count]


def arrangement(c):
    cols=[0];rows=[0]
    dep=[]
    out=[]
    costs=[]
    delay=[]
    for x in c.order:
        out.append(int(x in c.roots))
        for option in c.candidates[x]:
            dep.extend(sorted(c.index[k] for k in option.inputs if k in c.index))
            rows.append(len(dep))
            costs.append(option.local)
            delay.append(option.delay)
        cols.append(len(costs))
    return Flow(*map(ints,(cols,rows,dep,out,costs,delay))).validate()


def pack(record):
    buf=io.BytesIO()
    for key,value in record.items():
        require(value.dtype in (np.int32,np.float32,np.uint8,np.int64),'object data')
    np.savez(buf,**record)
    return zlib.compress(buf.getvalue(),3)


def unpack(data):
    with np.load(io.BytesIO(zlib.decompress(data)),allow_pickle=False) as contents:
        return {k:v for k,v in contents.items()}


def inflate(records):
    return Flow(**{k:records[k] for k in Flow.__annotations__}).validate()

