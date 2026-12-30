"""Enumerate circuit edits and check their complete programming domains."""
from seeds import (Path,read,restore,validate,raw,json,require,cpu,Counter,sha,Program,
    zlib,gc,shell,code as harvest,STUDIES,invert,dataclass,lru_cache,time,np,torch,
    outcome,stamp,arm,all_codes,challenge)
from twoport import Instantiated,legal,branch,FEES
from workloads import Rule
import ctypes as C
import sqlite3
import argparse

HERE=Path(__file__).resolve().parent
CELLS=20
PIN_LIMIT=11
SIZE=4+CELLS*4
META=16
EDIT=('bypass','gate','wire','insert','common')
COST=('price','pins','nodes','result','carry','from_state','through','dependent','both','fanout')


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'spectrum.cpp').read_bytes()+harvest().encode())


@lru_cache(1)
def backend():
    lib=C.CDLL(str(HERE/'_spectrum.so'))
    for name,n,m in [('search',2,5),('relate',0,2),('spectrum',1,4)]:
        f=getattr(lib,name)
        f.argtypes=[C.c_int]*n+[C.c_void_p]*m
        f.restype=C.c_int
    return lib


def pack(r):
    require(r.pins<=PIN_LIMIT and len(r.gates)<=CELLS,'native shape')
    return bytes((r.pins,len(r.gates),*r.roots))+bytes(x for e in r.gates for x in e)


def unpack(key):
    b=memoryview(key)
    n=b[1]
    require(4+4*n<=len(b),'truncated gates')
    return Program(b[0],tuple(tuple(b[4+4*j:8+4*j]) for j in range(n)),tuple(b[2:4]))


def ptr(*arrays):
    require(all(t.flags.c_contiguous for t in arrays),'contiguous buffers')
    return [t.ctypes.data for t in arrays]


def array(key):
    require(4<=len(key)<=SIZE,'width')
    return np.frombuffer(key.ljust(SIZE,b'\0'),np.uint8)


def truth(key):
    r=array(key)
    out=np.empty(1<<PIN_LIMIT,np.uint16)
    n=backend().relate(*ptr(r,out))
    require(n==1<<key[0],'bad circuit')
    return out[:n]


def orient(t,values):
    y=values&255
    n=values>>8
    if t.transition:
        u=invert(t)
        return [(y==u.emit)&(n==u.transition) for u in (t,u)]
    return [((n&15)==0)&((y&15)==(t.emit&15)),((n>>4)==15)&((y>>4)==(t.emit>>4)),y==t.emit]


def assignments(r,values):
    words=truth(pack(r))
    result={}
    for x in dict.fromkeys(values):
        valid=[(int(i),k) for k,v in enumerate(orient(x,words)) for i in np.flatnonzero(v)]
        require(valid,'uncovered instruction')
        result[x]=valid
    return result


def key_for(x):
    n=int(x[1])
    return bytes(x[:4+4*n])


@dataclass
class Batch:
    acts:object
    masks:object
    meta:object

    def __len__(self):return len(self.meta)
    def keys(self):return [key_for(v) for v in self.acts]
    def take(self,ix):return Batch(self.acts[ix],self.masks[ix],self.meta[ix])


@dataclass
class Spectrum:
    modes:tuple
    lookup:object

    @classmethod
    def make(cls,modes):
        # Each bit denotes a complete instruction. Inner bits are
        # nested relaxations of the exact domain by Hamming distance.
        modes=tuple(sorted(set(modes)))
        require(0<len(modes)<=64,'instruction count')
        table=np.zeros((65536,4),np.uint64)
        w=np.arange(65536,dtype=np.int32)
        for i,(y,n) in enumerate(modes):
            t=Rule(0,y,n,0,0)
            require(challenge(t)==(y,n),'uncanonical instruction')
            q=np.logical_or.reduce(orient(t,w))
            table[q,0]|=np.uint64(1<<i)
        for j in range(1,4):
            table[:,j]=table[:,j-1]
            for i in range(16):
                table[:,j]|=table[w^(1<<i),j-1]
        return cls(modes,table)

    def target(self,values):return self.demand(map(challenge,values))
    def demand(self,rows):return sum(1<<self.modes.index(v) for v in set(rows))

    def evaluate(self,keys):
        n=len(keys)
        buf=np.array([array(k) for k in keys],np.uint8)
        meta=np.zeros((n,META),np.int32)
        flags=np.zeros((n,4),np.uint64)
        require(backend().spectrum(n,*ptr(buf,self.lookup,flags,meta))==1,'invalid program')
        return Batch(buf,flags,meta)

    def expand(self,key,mask=31,cap=8192):
        r=array(key)
        while True:
            acts=np.zeros((cap,SIZE),np.uint8)
            meta=np.zeros((cap,META),np.int32)
            flags=np.zeros((cap,4),np.uint64)
            n=backend().search(mask,cap,*ptr(r,self.lookup,acts,flags,meta))
            require(0<=n<=1000000,'invalid edit request')
            if n<=cap:return Batch(acts[:n],flags[:n],meta[:n])
            cap=n


def dataset(db,n,begin=0):
    data=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
    items=data.execute('select idx,item from attempts where idx>=? and idx<? order by idx',(begin,n)).fetchall()
    require(len(items)==n-begin and all(i==j for i,(j,_) in enumerate(items,begin)),'missing teachers')
    return [json.loads(zlib.decompress(v)) for j,v in items]


def training(db,book,n):
    rows=dataset(db,n)
    parents=read(book)['parts']['train']
    details=[]
    for j,row in enumerate(rows):
        src=parents[j]
        require(row['digest']==src['digest'] and row['family']==src['family'],'mismatched parent')
        vals=restore(src)
        require(sorted(set(map(challenge,vals)))==list(map(tuple,row['demands'])),'modified challenge')
        details.append((src,vals,[pack(Program.parse(e['program'])) for e in row['entries']]))
    return details


def test(a):
    t=cpu()
    data=training(a.src,a.book,a.n)
    allm=sorted({challenge(x) for r,v,g in data for x in v})
    q=Spectrum.make(allm)
    stats=Counter()
    print('demands',allm,round(cpu()-t,3),flush=True)
    for j,(r,v,p) in enumerate(data):
        target=q.target(v)
        base=q.evaluate(p)
        require(np.all(base.masks[:,0]&target==target),'seed does not cover')
        for h in p:
            opened=q.expand(h,a.mutations)
            total=opened.masks[:,0]
            valid=total&target==target
            loss=opened.meta[:,0]
            head=unpack(h)
            stats.update(programs=1,edits=len(opened),valid=int(valid.sum()),
                         cheaper=int((valid&(loss<head.cost)).sum()),
                         reachable=int((valid&(loss<head.cost)).any()))
            ix=set(np.flatnonzero(valid)[:2].tolist())
            ix.update(np.linspace(0,len(opened)-1,a.tests).astype(int))
            for k in sorted(ix):
                key=key_for(opened.acts[k])
                z=unpack(key)
                b=truth(key)
                want=np.array([y+(n<<8) for y,n in (z.table(i) for i in range(1<<z.pins))])
                require(np.array_equal(b,want),'instruction simulation')
                require(bool(valid[k])==all(z.solve(v).values()),'incorrect coverage')
                d=opened.meta[k]
                require(z.cost==d[0] and z.path()[:2]==tuple(d[3:5]) and
                        tuple(max(0,t) for t in z.path()[2:])==tuple(d[5:7]),'bad accounting')
                stats.update(probes=1)
                if valid[k]:
                    opts=assignments(z,v)
                    design=Instantiated.checked(v,z,[opts[y][0] for y in v])
                    g=design.graph(r['width'],'linear')
                    validate(v,r['width'],{sha(g.binary()):g})
                    stats.update(proofs=1)
            if a.first:break
        print(j,dict(stats),round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('src',type=Path)
    p.add_argument('--tests',type=int,default=10)
    p.add_argument('--mutations',type=int,default=31)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--first',action='store_true')
    test(p.parse_args())

