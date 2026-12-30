"""Inverse proof language at a shared internal gate.

Each row of the language is a 16-bit set of possible two-input truth
functions for a single instruction, after quantifying over all *old*
programming pins. A replacement with fresh programming pins realizes a
language of its own. Intersecting every row is necessary and sufficient.
After substitution, recompute the domains of the complete new circuit.
"""
from repair import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as generator,Machine,STEPS,START,END,NT,META,
          alphabet,decode,outcome_set,stream,open_net,time,Corpus,goal,draw,fee,key_for,db_open,
          fetch,zlib,Domain,nearest,make,factors,defaultdict,dataclass,math,distance,cheapest,
          bits,verify,normalize,dataset,lru_cache,novelty)
from twoport import Trace,FIXED,AND,XOR,MUX,legal
from capabilities import ptr,array,C
from workloads import Rule
from tiles import parse,interpret,operate,OPS,FEE,ARITY,Macro,generate,load,evaluate,code as grammar
from itertools import product
import sqlite3

HERE=Path(__file__).resolve().parent


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'hinge.cpp').read_bytes()+(generator()+grammar()).encode())


@lru_cache(1)
def backend():
    lib=C.CDLL(str(HERE/'_hinge.so'))
    for tag,n in [('cut_language',3),('cover_cells',5)]:
        f=getattr(lib,tag)
        f.argtypes=[C.c_int]*n+[C.c_void_p]*4
        f.restype=C.c_int
    return lib


def signature(form):return ('x' in form)+2*('y' in form)


def tags(form):
    k=signature(form)
    require(k!=2,'unary programs use x')
    return (k!=0)+(k==3)


@dataclass
class Library:
    rows:tuple
    table:object

    @classmethod
    def create(cls,library):
        rows=tuple(r for r in library if signature(r.form)!=2)
        price=np.array([[r.cover,tags(r.form),r.price,sum(r.form.count(c) for c in OPS),r.pins]
                        for r in rows],np.uint16)
        require(len(rows)>0 and np.all(price[1:,2]>=price[:-1,2]),'ordered library')
        return cls(rows,price)


@lru_cache(32768)
def term(form):return parse(form)


def replace(rule,site,form):
    """Lower a replacement with fresh pins. Remove newly dead subgraphs."""
    cut,i,j=map(int,site[:3])
    first=FIXED+rule.pins
    require(0<=cut<len(rule.gates) and 0<=i<first+len(rule.gates) and
            0<=j<first+len(rule.gates) and (i!=j or i==0),'site')
    require((int(i!=0)+2*int(j!=0))==signature(form),'operand count')
    repl=first+cut
    pending=set()
    trace=Trace()
    pins=0
    def emit(e):
        nonlocal pins
        if e=='p':
            pins+=1
            return trace.pin(('new',pins))
        if e=='x':return visit(i)
        if e=='y':return visit(j)
        if type(e) is str:return int(e)
        if e[0]=='~':return 1^emit(e[1])
        return trace.gate(OPS.index(e[0]),*(emit(a) for a in e[1:]))
    def lit(x):return visit(x>>1)^(x&1)
    @lru_cache(None)
    def visit(q):
        if q<FIXED:return 2*q
        if q<first:return trace.pin(('old',q))
        require(q not in pending,'cyclic replacement')
        pending.add(q)
        if q==repl:v=emit(term(form))
        else:
            op,a,b,c=rule.gates[q-first]
            v=trace.gate(op,lit(a),lit(b),lit(c))
        pending.remove(q)
        return v
    top=tuple(lit(x) for x in rule.roots)
    return trace.finish(top)


@dataclass
class Space:
    slots:object
    relation:object
    rules:tuple
    source:bytes

    def __len__(self):return len(self.slots)

    @classmethod
    def compute(cls,key,modes,include=False):
        modes=tuple(modes)
        require(0<len(modes)<=64 and all(0<=k<=255 for t in modes for k in t)
              and all(len(t)==2 for t in modes),'bad requests')
        terms=np.array(modes,np.uint8)
        a=array(key)
        size=key[1]
        length=key[0]+size+FIXED
        cap=max(1,size*(1+(length-1)*length//2))
        require(cap<=30000,'too many sites')
        slots=np.empty((cap,8),np.uint8)
        masks=np.empty((cap,len(terms)),np.uint16)
        n=backend().cut_language(len(modes),cap,int(include),*ptr(a,terms,slots,masks))
        require(0<=n<=cap,'bad inverse image')
        return cls(slots[:n],masks[:n],modes,key)

    def narrow(self):
        keep=(self.relation!=0).all(1)
        return Space(self.slots[keep],self.relation[keep],self.rules,self.source)

    def pick(self,library,cap=2,budget=46):
        require(1<=cap<=128 and 0<=budget<=255,'search size')
        selected=np.empty((len(self),cap,2),np.int32)
        n=backend().cover_cells(len(self),len(self.rules),len(library.table),cap,budget,
                          *ptr(self.slots,self.relation,library.table,selected))
        require(0<=n<=cap*len(self),'overrun')
        return selected.reshape(-1,2)[:n]

    def lower(self,index,word,check=True):
        site=self.slots[index]
        if check:
            require(tags(word.form)==site[3] and (word.cover&self.relation[index]).all(),
                    'not a satisfying replacement')
        x=replace(unpack(self.source),site,word.form)
        require(len(x.gates)<=int(site[4])+sum(word.form.count(c) for c in OPS) and
                x.cost<=int(site[6])+word.price and x.pins<=int(site[5])+word.pins,'wrong boundary')
        return pack(x)

    def scores(self,moves,book):return self.slots[moves[:,0],6]+book.table[moves[:,1],2]


def scalar(rule,site,word,index):
    """Slow, independent one-bit interpreter. Neither cofactors nor spectra."""
    cut,a,b=map(int,site[:3])
    point=FIXED+rule.pins+cut
    def data(x):
        @lru_cache(None)
        def signal(t):
            if t==0:return 0
            if t<4:return (x>>(t-1))&1
            if t<FIXED+rule.pins:return (word>>(t-FIXED))&1
            if t==point:return (index>>(signal(a)+2*signal(b)))&1
            op,i,j,k=rule.gates[t-FIXED-rule.pins]
            y,z=lit(i),lit(j)
            if op==AND:return y*z
            if op==XOR:return y^z
            if op==MUX:return lit(k) if y else z
            raise ValueError('operation')
        def lit(k):return signal(k>>1)^(k&1)
        return tuple(map(lit,rule.roots))
    return tuple(sum(y<<x for x,y in enumerate(ys)) for ys in zip(*map(data,range(8)),strict=True))


def slow(space,index):
    head=unpack(space.source)
    demands=[Rule(0,y,n,0,0) for y,n in space.rules]
    out=np.zeros(len(demands),np.uint16)
    for f in range(16):
        tables=set(scalar(head,space.slots[index],w,f) for w in range(1<<head.pins))
        for j,t in enumerate(demands):
            if any(legal(t,y,n,k) for y,n in tables for k in range(3)):out[j]|=1<<f
    return out


def test(a):
    data=training(a.src,a.book,a.end)
    library=Library.create(load(a.lib))
    rng=np.random.default_rng(a.seed)
    t=cpu()
    d=Counter()
    for i in range(a.start,a.end):
        row,v,keys=data[i]
        modes=tuple(sorted(set(map(challenge,v))))
        spec=Spectrum.make(modes)
        target=spec.target(v)
        src=keys[i%len(keys)]
        if i%2:
            x=spec.expand(src,7,16384)
            src=key_for(x.acts[rng.integers(len(x))])
        h=cpu()
        q=Space.compute(src,modes,True)
        feasible=q.narrow()
        active=Space.compute(src,modes)
        idx=active.pick(library,a.top,48)
        dt=cpu()-h
        require(np.array_equal(feasible.slots,active.slots) and
                np.array_equal(feasible.relation,active.relation),'bad shortcut')
        d.update(n=1,time=dt,slots=len(q),open=len(active),moves=len(idx))
        for section in [q,active]:
            if not len(section):continue
            u=int(rng.integers(len(section)))
            cmp=slow(section,u)
            require(np.array_equal(cmp,section.relation[u]),'inverse mismatch')
            d.update(pairs=len(cmp)*16,cases=(1<<src[0])*len(cmp)*16)
        if len(idx):
            terms=[]
            hits=[]
            for k in rng.permutation(len(idx))[:a.draws]:
                j,s=idx[k]
                r=library.rows[s]
                out=active.lower(j,r)
                terms.append(out)
                hits.append(j)
            obs=spec.evaluate(terms)
            require((obs.masks[:,0]&target==target).all(),'macro refused')
            d.update(rebuilds=len(obs))
            pick=terms[int(fee(obs.meta).argmin())]
            prog=unpack(pick)
            table=prog.solve(v)
            require(all(table.values()),'independent solver disagrees')
            cell=Instantiated.checked(v,prog,[table[k][0] for k in v])
            graph=cell.graph(row['width'],'linear')
            validate(v,row['width'],{sha(graph.binary()):graph})
            d.update(proofs=1)
        print(i,dict(d),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','lib'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=16,draws=48,seed=817,top=5).items():p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())
