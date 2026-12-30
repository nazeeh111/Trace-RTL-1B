"""Move a prefix boundary inside the logic of a programmable state cell.

For a chain of positive unary factors write T_i = R_i o L_i. Instead of
scanning T, scan L_i o R_{i-1}. The current state is reconstructed before
computing each output. No storage is inserted and no clock is moved.
A negative edge on an internal node changes both adjacent polarities.
"""
from capabilities import (Program,Instantiated,Path,STUDIES,assignments,
     challenge,read,restore,validate,pack,unpack,key_for,require,sha,raw,cpu,np,training,
     json,argparse,Counter,lru_cache,time,torch,outcome,stamp,dataclass,code as search)
from twoport import S,FIXED,AND,XOR,MUX,Graph,Control,ports,branch,lut
from algebra import base,compose,execute
from prefix import network
import gzip


def code():return sha(Path(__file__).read_bytes()+search().encode())


@lru_cache(4096)
def factors(r):
    """A proof by construction that the state enters on a single chain.

    Return the ordered AND and OR operations, each with a side literal
    independent of the incoming state. Non-chain cells may still use
    direct composition in twoport.py.
    """
    start=r.pins+FIXED
    active=[i==S for i in range(start)]
    for k,a,b,c in r.gates:
        active.append(any(active[x>>1] for x in (a,b,c)))
    x=r.roots[1]
    out=[]
    while x>>1>=start:
        k,a,b,c=r.gates[(x>>1)-start]
        if k!=AND or active[a>>1]==active[b>>1]:return ()
        if active[b>>1]:a,b=b,a
        # !(x & b) = !x | !b
        out.append((x&1,b^(x&1)))
        x=a^(x&1)
    return tuple(reversed(out)) if x==2*S else ()


def linearize(g,program,a,b,pins):
    w=[0,a,b,0,*pins]
    def src(u):return w[u>>1]^(u&1)
    for k,x,y,z in program.gates:
        if k==AND:d=g.AND(src(x),src(y))
        elif k==MUX:d=g.MUX(src(x),src(y),src(z))
        else:d=g.XOR(src(x),src(y))
        w.append(d)
    return tuple((k,src(v)) for k,v in factors(program))


def operate(g,chain,x):
    for k,t in chain:x=g.OR(x,t) if k else g.AND(x,t)
    return x


def summarize(g,chain,k):
    # Given a sequence of AND and OR steps, construct a *redundant*
    # encoding of its two cofactors. No gate is needed to remove overlap
    # between set and pass. Constant-fold the neutral factor.
    if k==1:
        p,v=1,0
        for op,x in chain:
            if op:v=g.OR(v,x)
            else:p,v=g.AND(p,x),g.AND(v,x)
    elif k==2:
        p,v=0,1
        for op,x in chain:
            if op:p,v=g.OR(p,x),g.OR(v,x)
            else:v=g.AND(v,x)
    else:raise ValueError('unknown composition')
    return p,v


def agenda(n,lead,stride,span,skip=0):
    """Partition selected columns into shorter steps and one long step.

    Every endpoint remains available to readers. A long step uses an
    independent reduction for the suffix, with adjacent left and right
    children. No assumptions on propagate patterns.
    """
    require(0<=lead<=n and 2<=stride and 2<=span<=stride and skip>=0,'layout range')
    cells=[]
    def join(i,j):
        if j<=i:return
        h=(i+j)//2
        cells.append((i,j))
        join(i,h)
        join(h+1,j)
    for j in range(lead+stride,n-skip+1,stride):
        join(j-span+1,j)
    t=network(n,cells)
    t.graph()
    return t


def tree(n,style):
    if not isinstance(style,str):return style
    if style in ('linear','bk','sk','ks'):return base(n,style)
    p=int(style[0])
    lead,skip=(1,1) if len(style)>1 else (0,0)
    return agenda(n,lead,p,p,skip)


def variable(n,phase):
    if type(phase) is int:return (phase,)*n
    require(len(phase)==n,'wrong phase sequence')
    return tuple(phase)


@dataclass(frozen=True,slots=True)
class Scan:
    cell:Instantiated
    phase:object
    encoding:int

    def wires(self,ctrl,words,layout):
        a,b=words
        g=ctrl.g
        x=self.cell.rule
        k=self.encoding
        pins=[ctrl.lower(t) for t in self.cell.settings]
        n=len(a)-1
        shape=tree(n,layout)
        require(shape.n==n and n>=1 and len(b)==n+1 and k in (1,2),'bad word')
        steps=factors(x)
        q=variable(n,self.phase)
        require(steps and all(0<=i<=len(steps) for i in q),'inadmissible cut')
        links=[linearize(g,x,a[i],b[i],pins) for i in range(n)]
        left=[v[:j] for v,j in zip(links,q,strict=True)]
        right=[v[j:] for v,j in zip(links,q,strict=True)]
        seq=[()]+[l+r for l,r in zip([()]+right[:-1],left,strict=True)]
        edges=shape.graph()
        start=ctrl.signal(self.cell.initial)
        @lru_cache(None)
        def pair(loc):
            i,j=loc
            if i==j:return summarize(g,seq[i],k)
            lo,hi=edges[loc]
            return compose(g,k,pair(lo),pair(hi))
        @lru_cache(None)
        def state(j):
            if j==0:return start
            lo,hi=edges[0,j]
            s=state(lo[1])
            if hi[0]==hi[1]:return operate(g,seq[j],s)
            return execute(g,k,*pair(hi),s)
        states=[start]+[operate(g,right[i],state(i+1)) for i in range(n)]
        ys=[x.emit(g,i,j,s,pins)[0] for i,j,s in zip(a,b,states,strict=True)]
        return ys,states

    def render(self,ctrl,words,layout,policy=None,extra=None):
        require(not policy,'unexpected policy')
        g=ctrl.g
        a,b=words
        ys,states=self.wires(ctrl,words,layout)
        if extra is not None:
            clip=ctrl.choose(extra)
            ys=[g.AND(clip,y) for y in ys]
        if any(k is not None for k in self.cell.terminal):
            pin=a[-1],b[-1],states[-1]
            end=ctrl.choose(lut(g,t,pin) if t is not None else 0 for t in self.cell.terminal)
            ys[0]=g.OR(ys[0],end)
        return ys

    def graph(self,n,layout):
        m=(len(self.cell.initial)-1).bit_length()
        a,b,c=ports(m,n)
        g=Graph(2*n+m)
        ctrl=Control(g,[i*2 for i in c])
        g.out=self.render(ctrl,tuple([2*i for i in row] for row in (a,b)),layout)
        return g.prune()


def fingerprint(g):
    # Insertion order changes when independent gates move across the
    # scan boundary. Compare the same commutative, signed AIG structure.
    h=[sha(raw([i])) for i in range(g.n+1)]
    def label(x):return h[x>>1],x&1
    for a,b in g.gates[g.n+1:]:h.append(sha(raw(sorted((label(a),label(b))))))
    return tuple(map(label,g.out))


def test(a):
    data=training(a.src,a.book,a.n)
    t=cpu()
    d=Counter()
    for j,(row,values,programs) in enumerate(data):
        w=row['width']
        for key in programs[:a.take]:
            r=unpack(key)
            ops=factors(r)
            d['templates']+=1
            if not ops:continue
            d['chain']+=1
            options=assignments(r,values)
            cell=Instantiated.checked(values,r,[options[v][0] for v in values])
            reference=cell.graph(w,'linear')
            graphs={sha(reference.binary()):reference}
            before=fingerprint(reference)
            for k in (1,2):
                alternate=tuple(i%(len(ops)+1) for i in range(w-1))
                for phase in [*range(len(ops)+1),alternate]:
                    for layout in ('linear','bk','3','4x'):
                        net=Scan(cell,phase,k)
                        g=net.graph(w,layout)
                        h=sha(g.binary())
                        graphs[h]=g
                        d['circuits']+=1
                        if layout=='linear':require(fingerprint(g)==before,'linear mismatch')
            validate(values,w,graphs)
            d['unique']+=len(graphs)
        if j%8==0:print(j,dict(d),round(cpu()-t,3),flush=True)
    print('verified',dict(d),round(cpu()-t,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src'):p.add_argument(k,type=Path)
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--take',type=int,default=2)
    test(p.parse_args())

