"""Compile a five-node DAG of programmable two-input responses.

A and B are local input bits. Hidden nodes H, K each carry a function of
(A,B), potentially different for every mode, as long as one fixed circuit
can implement all of them. Three downstream nodes can read combinations
of A,B,H,K. The scalar controls are computed once for all data lanes.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'microcode'))
from lab import (restore,Relation,library,arm,static,sha,raw,require,cpu,time,resource,random,
        Counter,reference,read,np,stamp,Task,generate,outcome,fetch,db_open,zlib,json,argparse,code as kernel)
from basis import costs,low,apply,variable,lru_cache,C
from paths import composition
from symbols import semantic
import itertools


def code():return sha(Path(__file__).read_bytes()+(HERE/'mesh.cpp').read_bytes()+kernel().encode())


WIRES=((0,1),(0,2),(1,2),(0,3),(1,3),(2,3))
ORDERS=tuple(itertools.permutations(range(5)))


def shapes():
    # Exclude shapes with a hidden output used fewer than twice.
    for t in itertools.product(range(3),*(range(6) for _ in range(3))):
        seen=Counter(k for j in t for k in WIRES[j])
        if seen[2]<2 or seen[3]<2:continue
        if not t[0] and tuple((0,3,4,1,2,5)[x] for x in t)<t:continue
        yield t


SHAPES=tuple(shapes())
SIZE=len(SHAPES)*len(ORDERS)


@lru_cache(None)
def backend():
    lib=C.CDLL(str(HERE/'_mesh.so'))
    f=lib.mesh
    f.restype=C.c_int
    f.argtypes=[C.c_int]*3+[C.c_void_p]*6
    return f


@lru_cache(None)
def alphabet():return np.asarray([a+b for a in SHAPES for b in ORDERS],np.int32)


class Mesh:
    def __init__(self,rel,lib):
        self.rel=rel
        self.lib=lib
        self.bank,self.price=costs(lib)

    def run(self,keys):
        plans=np.ascontiguousarray(alphabet()[keys])
        p=len(plans)
        idx=np.full((p,5),-1,np.int32)
        witness=np.full((p,self.rel.n),-1,np.int32)
        freedoms=np.zeros((p,5),np.int32)
        args=self.rel.table,self.bank,plans,idx,witness,freedoms
        require(plans.shape==(p,9) and all(q.flags.c_contiguous for q in args),'solver dimensions')
        valid=backend()(self.rel.n,len(self.bank),p,*(q.ctypes.data for q in args))
        good=(idx>=0).all(1)
        require(valid>=0 and valid==good.sum() and (witness[good]>=0).all(),'solver error '+str(valid))
        bill=self.price[idx].sum(1)
        bill[~good]=10000
        return bill,idx,witness,freedoms

    def materialize(self,key,indices,points):
        rel=self.rel
        hardware=(0,)+SHAPES[key//len(ORDERS)]
        caps=tuple(int(x) for x in self.bank[indices])
        def instruction(i,point):
            a,b=10,12
            h=point&15
            k=point>>4&15
            modes=rel.spec[i][point>>8]
            wants=(1<<h,1<<k,*modes)
            values=[]
            for mask,need,pins in zip(caps,wants,hardware,strict=True):
                u,v=((a,b,h,k)[j] for j in WIRES[pins])
                value=next((w for w in range(16) if mask>>w&1 and need>>apply(w,u,v)&1),None)
                require(value is not None,'bad internal instruction')
                values.append(value)
            return values
        roles=[instruction(i,int(q)) for i,q in enumerate(points)]
        words=[variable(0),variable(1)]
        for j,gate in enumerate(hardware):
            digits=tuple(roles[i][j] for i in rel.indices)
            words.append(self.lib.lower(digits,rel.m,tuple(words[x] for x in WIRES[gate])))
        for i,w in enumerate(words[2:4]):
            require(semantic(w,2,rel.m)==tuple(int(points[t])>>(4*i)&15 for t in rel.indices),'wrong hidden function')
        return rel.check(tuple(words[-3:]),tuple((int(v)>>8)<<4 for v in points))

    def ranked(self,keys,width,take):
        bill,idx,proof,freedom=self.run(keys)
        seen=set()
        chosen=[]
        for j in np.argsort(bill,kind='stable'):
            if bill[j]>=10000:break
            key=int(keys[j])
            signature=(tuple(idx[j]),key//len(ORDERS),tuple(proof[j]))
            if signature in seen:continue
            seen.add(signature)
            b=self.materialize(key,idx[j],proof[j])
            chosen.append((key,b,int(bill[j]),composition(b,width)))
            if len(chosen)==take:break
        return chosen,bill,freedom


def test(a):
    t=cpu()
    lib=library()
    print(len(SHAPES),SIZE,len(costs(lib)[0]),round(cpu()-t,4),flush=True)
    c=Counter()
    rows=read(a.parents)['parts']['train']
    rng=random.Random(217)
    for j,r in enumerate(rows[:a.end]):
        w=r['width']
        rel=Relation(restore(r),arm(r) if a.style=='mixed' else a.style)
        t=cpu()
        fixed,b=static(rel,lib)
        u,y=reference(restore(r),w)
        ref=composition(b,w)[0]
        require(u.load(b.graph(w,'bk',None))==y,'reference')
        c['static']+=cpu()-t
        m=Mesh(rel,lib)
        keys=rng.sample(range(SIZE),min(a.budget,SIZE))
        t=cpu()
        options,bill,rest=m.ranked(keys,w,a.take)
        c.update(total=len(bill),valid=int((bill<10000).sum()),parents=1,search=cpu()-t)
        if not options:continue
        key,b,price,score=min(options,key=lambda k:k[-1])
        c.update(covered=1,better=int(price<fixed),ties=int(price==fixed),worse=int(price>fixed),
                  gain=(1.-price/fixed)*100,proxy=(1.-score[0]/ref)*100,wins=int(score[0]<ref))
        t=cpu()
        for k,circuit,_,_ in options[:a.prove]:
            g=circuit.graph(w,'bk')
            require(u.load(g)==y,'word proof')
            c.update(proved=1)
        c.update(check=cpu()-t)
        if j<4 or j%8==7:print(j,rel.style,fixed,price,score[0],ref,key,{k:round(v,3) for k,v in c.items()},flush=True)
    print(dict(c),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parents',type=Path)
    p.add_argument('--style',default='mixed',choices=['free','blank','mixed','steady'])
    for k,v in dict(end=64,budget=512,take=6,prove=1).items():p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())
