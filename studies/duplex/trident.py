"""Exact constraints and offline teachers for three-observation programs.

For one operation the boundary is the union over scalar settings of all
Boolean completions. The program may be used iff its truth set intersects
each operation's union. The eight bits of one completion are not eight
independent choices. Confirm every operation on the rebuilt whole graph.
"""
from hinge import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
        training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
        argparse,challenge,CELLS,PIN_LIMIT,code as parent,time,fee,key_for,db_open,fetch,zlib,make,
        factors,defaultdict,dataclass,math,verify,normalize,dataset,lru_cache,novelty,sqlite3,
        Trace,FIXED,AND,XOR,MUX,legal,Rule,ptr,array,C,operate,OPS,FEE,ARITY,Macro,product,HERE)
from gate_intersections import header,kernel,code as inverse
import gzip

ABC='xyz'
VARIABLES=dict(zip(ABC,(170,204,240)))


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'formulas.cpp').read_bytes()+
               (HERE/'trident.cpp').read_bytes()+(parent()+inverse()).encode())


@lru_cache(1)
def backend():
    lib=C.CDLL(str(HERE/'_trident.so'))
    for tag,k,n in [('triple_language',3,5),('triple_cover',5,6)]:
        f=getattr(lib,tag)
        f.argtypes=[C.c_int]*k+[C.c_void_p]*n
        f.restype=C.c_int
    return lib


@lru_cache(150000)
def parse(s):
    def read_term(i):
        require(i<len(s),'expression too short')
        c=s[i]
        if c in 'xyzp01':return i+1,c
        require(c in '~&^?','opcode')
        i+=1
        children=[]
        for _ in range(1 if c=='~' else ARITY[OPS.index(c)]):
            i,y=read_term(i)
            children.append(y)
        return i,(c,*children)
    end,t=read_term(0)
    require(end==len(s),'expression too long')
    return t


def truth_set(s):
    def run(x):
        if type(x) is str:
            if x=='p':return (0,255)
            return (VARIABLES[x] if x in VARIABLES else 255*int(x),)
        if x[0]=='~':return tuple(255^v for v in run(x[1]))
        k=OPS.index(x[0])
        return tuple(operate(k,*v) for v in product(*(run(q) for q in x[1:])))
    return sum(1<<i for i in set(run(parse(s))))


def masks(values):
    return np.frombuffer(b''.join(int(v).to_bytes(32,'little') for v in values),'<u8').reshape(-1,4)


def unpack_masks(table):return tuple(int.from_bytes(a,'little') for a in table)


@dataclass
class Library:
    rows:tuple
    table:object
    language:object

    @classmethod
    def read(cls,path,strict=False):
        rows=[]
        with path.open() as f:
            tag,rev,n,k=f.readline().split()
            require(tag=='traces' and rev=='1','library header')
            for i,line in enumerate(f):
                price,pins,depth,s,b=line.split()
                q=Macro(int(price),int(pins),int(depth),s,int(b,16))
                require(0<q.cover.bit_length()<=256 and q.pins==s.count('p')<=int(k) and
                        0<q.price<=int(n) and all(z in s for z in ABC) and
                        q.price==sum(j*s.count(op) for j,op in zip(FEE,OPS)),'entry format')
                if strict or i%173==0:require(truth_set(s)==q.cover,'bad truth set')
                rows.append(q)
        require(len(rows)>0 and sorted(rows)==rows and len({q.cover for q in rows})==len(rows),'duplicate')
        table=np.array([[x.price,sum(x.form.count(g) for g in OPS),x.pins,x.depth] for x in rows],np.uint8)
        return cls(tuple(rows),table,masks(x.cover for x in rows))


def splice(src,site,expr):
    """Use the original pin once wherever it is shared. Each fresh pin
    belongs to exactly one leaf, even when two subexpressions look alike.
    """
    cut,x,y,z=map(int,site[:4])
    start=FIXED+src.pins
    ports=dict(zip(ABC,[x,y,z]))
    require(0<=cut<len(src.gates) and 0<x<y<z<start+len(src.gates),'bad cut')
    graph=Trace()
    active=set()
    pins=0
    def build(e):
        nonlocal pins
        if e=='p':
            pins+=1
            return graph.pin(('new',pins))
        if type(e) is str:return visit(ports[e]) if e in ports else int(e)
        label=e[0]
        if label=='~':return 1^build(e[1])
        return graph.gate(OPS.index(label),*(build(q) for q in e[1:]))
    def read(x):return visit(x>>1)^(x&1)
    @lru_cache(None)
    def visit(i):
        if i<FIXED:return 2*i
        if i<start:return graph.pin(('old',i))
        require(i not in active,'reconnection loop')
        active.add(i)
        if i==start+cut:v=build(parse(expr))
        else:
            op,a,b,c=src.gates[i-start]
            v=graph.gate(op,read(a),read(b),read(c))
        active.remove(i)
        return v
    roots=tuple(map(read,src.roots))
    return graph.finish(roots)


@dataclass
class Space:
    source:bytes
    operations:tuple
    positions:object
    languages:object
    possible:int
    examined:int

    def __len__(self):return len(self.positions)

    @classmethod
    def create(cls,src,modes,ceiling):
        modes=tuple(modes)
        require(0<len(modes)<=64 and all(len(t)==2 and
                  all(0<=q<=255 for q in t) for t in modes),'instruction type')
        term=np.array(modes,np.uint8)
        k=array(src)
        cap=min(1024,max(1,math.comb(max(3,src[0]+src[1]+2),3)))
        while True:
            slots=np.empty((cap,8),np.uint8)
            bits=np.empty((cap,len(modes),4),np.uint64)
            stat=np.zeros(2,np.int32)
            n=backend().triple_language(len(modes),cap,ceiling,*ptr(k,term,slots,bits,stat))
            if n!=-2:break
            require(cap<150000,'space too large')
            cap=min(150000,cap*3)
        require(0<=n<=cap,'invalid native space')
        return cls(src,modes,slots[:n],bits[:n],int(stat[0]),int(stat[1]))

    def index(self,choice):
        return Space(self.source,self.operations,self.positions[choice].copy(),self.languages[choice].copy(),
                    self.possible,self.examined)

    def solve(self,book,ceiling=46,count=1):
        require(0<ceiling<255 and 1<=count<=128,'search caps')
        out=np.empty((len(self),count,2),np.int32)
        stats=np.zeros(2,np.uint64)
        n=backend().triple_cover(len(self),len(self.operations),len(book.rows),count,ceiling,
                             *ptr(self.positions,self.languages,book.table,book.language,out,stats))
        require(0<=n<=len(self)*count,'native result')
        return out.reshape(-1,2)[:n],stats.tolist()

    def clauses(self,i):return kernel(unpack_masks(self.languages[i]))

    def lower(self,i,form):
        c=truth_set(form)
        require(all(c&int(t) for t in self.clauses(i)),'incomplete program')
        pos=self.positions[i]
        x=splice(unpack(self.source),pos,form)
        require(x.cost<=int(pos[6])+sum(j*form.count(op) for j,op in zip(FEE,OPS))
                and x.pins<=int(pos[5])+form.count('p') and
                len(x.gates)<=int(pos[4])+sum(form.count(op) for op in OPS),'cone charge')
        return pack(x)


def brute_force(x,pos,modes):
    """Independent relation construction over all old pin settings."""
    idx,a,b,c=map(int,pos[:4])
    start=FIXED+x.pins
    target=start+idx
    rules=[Rule(0,y,n,0,0) for y,n in modes]
    accepted=[0]*len(rules)
    constants=np.arange(256,dtype=np.int32)
    for p in range(1<<x.pins):
        @lru_cache(None)
        def word(i):
            if i==0:return 0
            if i<4:return (170,204,240)[i-1]
            if i<start:return 255*((p>>(i-FIXED))&1)
            if i==target:
                which=[((word(a)>>h)&1)+2*((word(b)>>h)&1)+4*((word(c)>>h)&1) for h in range(8)]
                return sum(((constants>>k)&1)<<h for h,k in enumerate(which))
            k,u,v,w=x.gates[i-start]
            return operate(k,lit(u),lit(v),lit(w))
        def lit(i):return word(i//2)^(255*(i&1))
        yy,nn=np.broadcast_arrays(*map(lit,x.roots),constants)[:2]
        for j,t in enumerate(rules):
            seen={a+256*b for a,b in zip(yy.tolist(),nn.tolist())}
            legal_pairs={u for u in seen if any(legal(t,u%256,u//256,k) for k in range(3))}
            accepted[j]|=sum(1<<h for h,(y,n) in enumerate(zip(yy.tolist(),nn.tolist())) if y+n*256 in legal_pairs)
    return accepted


def test(a):
    torch.set_num_threads(1)
    t=cpu()
    data=training(a.src,a.book,a.end)
    lib=Library.read(a.lib,a.strict)
    d=Counter()
    print('setup',sha(a.lib.read_bytes()),len(lib.rows),cpu()-t,flush=True)
    rng=np.random.default_rng(a.seed)
    for j in range(a.start,a.end):
        parent,v,keys=data[j]
        ops=tuple(sorted(set(map(challenge,v))))
        rules=Spectrum.make(ops)
        target=rules.target(v)
        key=keys[j%len(keys)]
        if j%2:
            x=rules.expand(key,7,16384)
            key=key_for(x.acts[rng.integers(len(x))])
        h=cpu()
        space=Space.create(key,ops,a.ceiling)
        build=cpu()-h
        z=cpu()
        candidates,stats=space.solve(lib,a.ceiling,a.top)
        d.update(rows=1,open=len(space),examined=space.examined,possible=space.possible,build=build,solve=cpu()-z,
                  matches=len(candidates),lookups=stats[0],filtered=stats[1])
        if len(space):
            s=int(rng.integers(len(space)))
            want=brute_force(unpack(key),space.positions[s],ops)
            require(unpack_masks(space.languages[s])==tuple(want),'triple relation')
            d.update(relations=len(ops),settings=256*len(ops)*(1<<key[0]))
        if len(candidates):
            variants=[space.lower(s,lib.rows[b].form)
                   for s,b in candidates[rng.permutation(len(candidates))[:a.keep]]]
            bulk=rules.evaluate(variants)
            require(np.all(bulk.masks[:,0]&target==target),'bad expression')
            for k in variants[:1]:
                cell=unpack(k)
                feasible=cell.solve(v)
                require(all(feasible.values()),'solver disagrees')
                chosen=Instantiated.checked(v,cell,[feasible[g][0] for g in v])
                graph=chosen.graph(parent['width'],'linear')
                validate(v,parent['width'],{sha(graph.binary()):graph})
                d.update(proofs=1)
            d.update(rebuilt=len(variants))
        print(j,dict(d),round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','lib'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=12,keep=40,top=2,ceiling=44,seed=171).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--strict',action='store_true')
    test(p.parse_args())
