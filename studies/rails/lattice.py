"""A compositional code generator for arbitrary legal interval DAGs.

Every non-initial interval may choose its own code. A program is not a
topology or a name of an adder. It specifies the relation and synthesis
preference at every internal state. Its choices also change the logic
synthesized at all downstream consumers, including anchored carries.
"""
from algebra import (Graph,CODES,OUTPUT,synthesize,require,raw,sha,Path,np,time,cpu,
         json,itertools,Counter,lru_cache,dataclass,resource,argparse,code as macros)
from basis import (Relation,Control,library,lut,restore,load,low,costs,SPECS,ports,
                   assign,random,Block,SHAPES,STYLES,equivalence,code as grammar)
from experiments import Network,base,explore,graph,unpack,cells


def code():return sha(Path(__file__).read_bytes()+(macros()+grammar()).encode())


@dataclass(frozen=True)
class Wiring:
    length:int
    cells:tuple
    edges:tuple
    fanout:tuple
    outputs:tuple

    @property
    def k(self):return len(self.cells)

    @property
    def latent(self):return self.k-self.length

    def network(self):return Network(self.length,tuple(sorted(self.cells)))

    def decode(self,g,initial,p,v,program,style=0,log=None):
        require(len(program)==self.latent and all(0<=r<OUTPUT for r in program),'code length')
        require(len(p)==len(v)==self.length,'operands')
        states=[(OUTPUT,(initial,0))]+[(0,t) for t in zip(p,v,strict=True)]
        kinds=tuple(program)+(OUTPUT,)*self.length
        for i,(left,right) in enumerate(self.edges):
            a,x=states[left]
            b,y=states[right]
            c=kinds[i]
            op=synthesize(a,b,c,style)
            z=op.apply(g,x+y)
            states.append((c,z))
            if log is not None:log.append((a,b,c,op.size,op.depth))
        return [initial]+[states[k][1][0] for k in self.outputs]

    def tokenization(self,codes):
        require(len(codes)==self.latent,'wrong program')
        slots=(OUTPUT,)+(0,)*self.length+tuple(codes)+(OUTPUT,)*self.length
        return [(slots[i],slots[j],slots[t]) for t,(i,j) in
                      enumerate(self.edges,self.length+1)]


@lru_cache(8192)
def organize(network):
    edges=network.graph()
    n=network.n
    seq=sorted(edges,key=lambda x:(not x[0],x[1]-x[0],x[1]))
    ids={(i,i):i for i in range(n+1)}
    uses=[0]*(n+1+len(seq))
    refs=[]
    for i,x in enumerate(seq,n+1):
        a,b=map(ids.__getitem__,edges[x])
        ids[x]=i
        require(a<i and b<i,'noncausal edge')
        uses[a]+=1
        uses[b]+=1
        refs.append((a,b))
    outs=tuple(ids[0,j] for j in range(1,n+1))
    for i in outs:uses[i]+=1
    require(all(i>0 for i in uses[n+1:]),'unused intervals')
    return Wiring(n,tuple(seq),tuple(refs),tuple(uses),outs)


def execute(ctrl,ops,block,wiring,program,style=0,extra=None):
    g=ctrl.g
    p,v,z=ctrl.column(block.cols,ops)
    start=ctrl.signal(block.initial)
    cc=wiring.decode(g,start,p[:-1],v[:-1],program,style)
    gate=ctrl.signal(block.gate) if extra is None else ctrl.choose(
                k*t for k,t in zip(block.gate,extra,strict=True))
    enabled=ctrl.signal(block.enable)
    ys=[g.AND(gate,g.XOR(t,g.AND(enabled,c))) for c,t in zip(cc,z,strict=True)]
    if any(x is not None for x in block.terminal):
        state=(ops[0][-1],ops[1][-1],cc[-1])
        final=ctrl.choose(lut(g,t,state) if t is not None else 0 for t in block.terminal)
        ys[0]=g.OR(ys[0],final)
    return ys,cc


def circuit(wiring,program,block,style=0):
    m=(len(block.initial)-1).bit_length()
    n=wiring.length+1
    a,b,c=ports(m,n)
    g=Graph(m+2*n)
    ctrl=Control(g,[2*i for i in c])
    inputs=tuple([2*i for i in row] for row in (a,b))
    g.out=execute(ctrl,inputs,block,wiring,program,style)[0]
    return g.prune()


def materialize(row,lib,style='free'):
    rel=Relation(restore(row),style)
    v,idx,live=rel.solve(lib)
    j=int(v.argmin())
    mask=tuple(map(int,costs(lib)[0][idx[j]]))
    choice=tuple(map(low,map(int,live[j])))
    return rel.program(lib,SPECS[j][:3],mask,choice)


def verify(a):
    b=load(a.book)
    lib=library()
    totals=Counter()
    t=cpu()
    for k,row in enumerate(b['parts']['train'][:a.end]):
        rng=random.Random('nine.1.'+row['digest'])
        block=materialize(row,lib,rng.choice(STYLES))
        n=row['width']-1
        plans=[base(n,key) for key in ('bk','ks','sk','linear')]
        plans.append(explore(n,rng,rng.uniform(.1,.95)))
        pool={}
        for net in plans:
            w=organize(net)
            require(w.network()==net,'identity')
            standard=block.graph(row['width'],net)
            pool[sha(standard.binary())]=standard
            proposals=[(j,)*w.latent for j in range(OUTPUT)]
            proposals.extend(tuple(rng.randrange(OUTPUT) for _ in range(w.latent)) for _ in range(4))
            for program in proposals:
                g=circuit(w,program,block,rng.randrange(2))
                pool[sha(g.binary())]=g
                triples=w.tokenization(program)
                totals.update(commands=w.k,code_changes=sum(int(a!=c and c!=OUTPUT) for a,b,c in triples),
                     programs=1,gates=g.score()[0])
        totals.update(rows=1,unique=len(pool),nodes=equivalence(row,pool))
        if k in (0,2,5,11) or (k+1)%24==0:print(k,dict(totals),round(cpu()-t,3),flush=True)
    print('pass',dict(totals),cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--end',type=int,default=48)
    verify(p.parse_args())
