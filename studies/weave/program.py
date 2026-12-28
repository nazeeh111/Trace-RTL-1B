"""Joint preimage synthesis of programmable bit slices.

Each action emits a gate backwards, leaving an exact relation on the
three wires live at its inputs. Layers may introduce, destroy or move
correlations, and may choose a different scalar for every opcode.
A state always denotes obligations on the entire vector of wires.

One row fits in a byte. Four such bytes encode a product of sets of
three-bit values, one set per assignment of a and b. A mode is a union
of such products. Do not merge products by taking unions of their rows.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tiles'))
from basis import (Relation,Block,library,load,restore,np,C,lru_cache,sha,raw,require,
         STYLES,low,costs,cpu,random,argparse,Counter,resource,equivalence,time,
         SPECS,apply,dataclass,db_open,zlib,json,stamp,code as semantics)
from symbols import op,scalar,variable,flip,semantic,parts,basis
from optimum import antichain
from itertools import permutations,product,combinations
from audit import write


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'contracts.cpp').read_bytes()+semantics().encode())


# A register can read another live register, a primary lane input, or
# a new scalar control. Keep gates which have a use for the old value.
@dataclass(frozen=True,slots=True)
class Gate:
    out:int
    op:str
    args:tuple
    neg:int=0

    @property
    def cost(self):return dict(xor=6,mux=7,land=3,lor=3)[self.op]

    @property
    def alternatives(self):return 2 if 5 in self.args else 1

    def evaluate(self,x):
        a,b,*c=tuple(x[k]^(self.neg>>i&1) for i,k in enumerate(self.args))
        if self.op=='xor':return a^b
        if self.op=='mux':return c[0] if a else b
        if self.op=='lor':return a|b
        if self.op=='land':return a&b
        raise ValueError('unknown gate')

    def emit(self,items,full):
        args=tuple(flip(items[k],full) if self.neg>>i&1 else items[k] for i,k in enumerate(self.args))
        return op(self.op.removeprefix('l'),full,*args)

    def identifier(self):return (self.out,self.op,self.args,self.neg)


def vocabulary():
    for t in range(3):
        for s in range(6):
            if s==t:continue
            yield Gate(t,'xor',(t,s))
            for f in ('land','lor'):
                yield Gate(t,f,(t,s))
                if s!=5:yield Gate(t,f,(t,s),2)
    for t in range(3):
        for s in range(5):
            if s!=t:
                for inv in range(2):yield Gate(t,'mux',(5,t,s),inv*4)
    # Fixed data selectors, scalar endpoints, and the old coordinate
    # itself as the selector of two distinct sources.
    for t in range(3):
        rest=[i for i in range(6) if i!=t]
        for a,b in combinations(rest,2):
            for j in (0,2,4,6):
                if (a==5 and j&2) or (b==5 and j&4):continue
                yield Gate(t,'mux',(t,a,b),j)
        for a,b in permutations(rest,2):
            if a==5:continue
            for j in ((0,) if b==5 else (0,4)):
                yield Gate(t,'mux',(a,t,b),j)


GATES=tuple(t for t in vocabulary() if len(set(t.args))==len(t.args))
require(len(set(GATES))==len(GATES),'duplicate gates')
SIMPLE=sum(t.op!='mux' or t.args[0]==5 for t in GATES)


@lru_cache(None)
def transitions():
    out=np.zeros((len(GATES),2,4,256),np.uint8)
    masks=np.arange(256)
    for j,g in enumerate(GATES):
        for control in range(g.alternatives):
            for x in range(4):
                for s in range(8):
                    w=(s&1,s>>1&1,s>>2&1,x&1,x>>1,control)
                    v=g.evaluate(w)
                    y=(s&~(1<<g.out))|(v<<g.out)
                    out[j,control,x]|=(((masks>>y)&1)<<s).astype(np.uint8)
    return out,np.array([g.alternatives for g in GATES],np.int32),np.array([g.cost for g in GATES],np.int32)


def rectangle(choices):
    if not all(choices):return 0
    values=[tuple(k for k in range(16) if allowed>>k&1) for allowed in choices]
    rows=[]
    for x in range(4):
        legal=[set((k>>x)&1 for k in vs) for vs in values]
        rows.append(sum(1<<(i+2*j+4*k) for i,j,k in product(*legal)))
    for t,v in zip(choices,values,strict=True):
        options=[{(k>>x)&1 for k in v} for x in range(4)]
        require(sum(1<<sum(bit<<j for j,bit in enumerate(a)) for a in product(*options))==t,
                'nonrectangular input')
    return sum(w<<(8*j) for j,w in enumerate(rows))


@lru_cache(None)
def target(row):return tuple(rectangle(q) for q in row)


@lru_cache(None)
def backend():
    f=C.CDLL(str(HERE/'_contracts.so')).contracts
    f.restype=C.c_int
    f.argtypes=[C.c_int]*5+[C.c_void_p]*9
    return f


def arrays(sequences):
    if isinstance(sequences,np.ndarray):return np.ascontiguousarray(sequences,np.int32)
    d=max(map(len,sequences))
    return np.array([tuple(z)+(-1,)*(d-len(z)) for z in sequences],np.int32)


class Task:
    def __init__(self,rel,lib):
        self.rel=rel
        self.lib=lib
        self.bank,self.price=antichain(lib)
        self.spec=np.array(list(map(target,rel.spec)),np.uint32)
        require(self.spec.shape==(rel.n,4) and 0<rel.n<=96,'unsupported mode count')

    def run(self,paths):
        seq=arrays(paths)
        n,depth=seq.shape
        y=np.zeros((n,18+2*self.rel.n),np.int32)
        f=np.zeros((n,16),np.float32)
        tran,nchoices,price=transitions()
        arrays_=(self.spec,self.bank,self.price,tran,nchoices,price,seq,y,f)
        require(all(v.flags.c_contiguous for v in arrays_),'discontiguous')
        ok=backend()(self.rel.n,len(self.bank),len(GATES),n,depth,*(v.ctypes.data for v in arrays_))
        require(ok>=0 and int((y[:,0]>=0).sum())==ok,'gate solver '+str(ok))
        return y,f

    def lower(self,path,row):
        path=tuple(map(int,path))
        require(all(0<=t<len(GATES) for t in path),'command')
        require(0<=row[0]==sum(row[6:9])+sum(GATES[k].cost for k in path)
                 and row[1]==min(row[12:18]) and row[1]>=row[2],'price')
        m=self.rel.m
        full=basis(m)[0]
        terms=[int(v) for v in row[18::2]]
        choices=[int(v) for v in row[19::2]]
        require(len(terms)==len(choices)==self.rel.n,'role count')
        cols=[]
        for j in range(3):
            digits=tuple((terms[i]>>(4*j))&15 for i in self.rel.indices)
            require(all(int(row[3+j])>>v&1 for v in digits),'unsupported terminal')
            cols.append(self.lib.lower(digits,m))
        for pos in reversed(range(len(path))):
            gate=GATES[path[pos]]
            word=sum(((choices[i]>>(2+pos))&1)<<j for j,i in enumerate(self.rel.indices))
            inputs=cols+[variable(0),variable(1),scalar(word)]
            cols[gate.out]=gate.emit(inputs,full)
        phases=tuple((w&3)<<4 for w in choices)
        return self.rel.check(tuple(cols),phases)


def test(a):
    start=cpu()
    lib=library()
    rng=random.Random(168)
    book=load(a.book)
    count=Counter()
    print(len(GATES),SIMPLE,len(antichain(lib)[0]),flush=True)
    for i,r in enumerate(book['parts']['train'][:a.end]):
        vals=restore(r)
        pool={}
        for style in STYLES:
            rel=Relation(vals,style)
            task=Task(rel,lib)
            paths=[()]+[(j,) for j in range(len(GATES))]
            for _ in range(255):
                paths.append(tuple(rng.randrange(len(GATES)) for k in range(rng.randint(2,6))))
            y,f=task.run(paths)
            idx=np.flatnonzero(y[:,0]>=0)
            require(len(idx) and idx[0]==0,'identity')
            j=int(idx[y[idx,0].argmin()])
            take=set(rng.sample(idx.tolist(),min(len(idx),a.samples)))|{0,j}
            for k in take:
                q=task.lower(paths[k],y[k])
                g=q.graph(r['width'],'bk')
                pool[sha(g.binary())]=g
            v=int(rel.solve(lib)[0].min())
            count.update(rows=1,visits=len(paths),legal=len(idx),checked=len(take),
                         classic=v,plain=int(y[0,0]),best=int(y[j,0]),better=int(y[j,0]<v))
        count.update(n=1,circuits=len(pool),nodes=equivalence(r,pool))
        if i in (0,1,3) or (i+1)%16==0:print(i,dict(count),cpu()-start,flush=True)
    print('done',dict(count),cpu()-start,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--end',type=int,default=48)
    p.add_argument('--samples',type=int,default=10)
    test(p.parse_args())
