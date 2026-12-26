"""Discover word steering in an AIG without input names or RTL opcodes."""
from routing import (HERE,FORGE,Graph,Table,sha,version,check,C,sys,np,lru_cache,verify,
                     emit,Path,render,uniform)
import itertools
from dataclasses import dataclass
from collections import Counter,defaultdict
sys.path.append(str(FORGE/'engine'))
from radix import mux


def fingerprint():
    return sha(Path(__file__).read_bytes()+(HERE/'extract.cpp').read_bytes()+
               (FORGE/'engine/radix.py').read_bytes()+version().encode())


@lru_cache(None)
def library():
    op=C.CDLL(str(HERE/'_extract.so')).cofactor_bus
    vec=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    op.argtypes=[C.c_int]*3+[vec]*4
    op.restype=C.c_int
    return op


def discover(g,k=7):
    """Shared decode cuts, frequently co-occurring predicates and their unions."""
    check(2<=k<=9,'width')
    gates=range(g.n+1,len(g.gates))
    refs=Counter(v>>1 for i in gates for v in g.gates[i])
    counts=Counter()
    controls={}
    for i in gates:
        m=mux(g,2*i)
        if m:
            s=m[0]>>1
            controls[i]=s,m[1]>>1,m[2]>>1
            counts[s]+=1
    # Use bounded k-feasible cuts. Rank smaller decoder supports first.
    cuts=[[frozenset([v])] for v in range(g.n+1)]
    hits=Counter()
    weight=Counter()
    related=Counter()
    frontier=[frozenset() for v in range(g.n+1)]
    for i in gates:
        a,b=(v>>1 for v in g.gates[i])
        choices={x|y for x in cuts[a] for y in cuts[b] if len(x|y)<=k}
        best=sorted(choices,key=lambda x:(len(x),tuple(sorted(x))))
        if refs[i]>=3:
            for key in best:
                if len(key)>=2 and 0 not in key:
                    hits[key]+=1
                    weight[key]+=refs[i]
        cuts.append([frozenset([i])]+best[:5])
        if i in controls and counts[controls[i][0]]>=2:
            s,u,v=controls[i]
            p=frontier[u]
            q=frontier[v]
            here=(p|q)|{s}
            if len(here)>k:here=(p if len(p)>=len(q) else q)|{s}
            if len(here)>k:here=frozenset([s])
        else:
            u,v=sorted([a,b],key=lambda x:(-refs[x],x))
            if refs[u]>=4 and refs[u]>=2*refs[v] and len(frontier[v])<k:here=frontier[v]|{u}
            else:here=frozenset()
        if 2<=len(here)<=k:related[here]+=1
        frontier.append(here)
    ranks=Counter()
    for cut in hits:
        if hits[cut]>=2:ranks[cut]+=weight[cut]/(1+.15*len(cut))
    for cut,score in related.items():
        if score>=2:ranks[cut]+=score*len(cut)
    for size in range(2,min(k,len(counts))+1):
        group=counts.most_common(size)
        if group[-1][1]>=3:ranks[frozenset(x for x,v in group)]+=sum(v for x,v in group)
    strong=[s for s,c in ranks.most_common(14)]
    for a,b in itertools.combinations(strong,2):
        both=a|b
        if both in ranks or len(both)>k:continue
        ranks[both]=min(ranks[a],ranks[b])*.95
    return sorted([tuple(sorted(c)) for c in ranks],key=lambda c:(-ranks[frozenset(c)],len(c),c))


@dataclass
class Region:
    controls:tuple
    roots:tuple
    table:Table
    leaves:tuple
    removed:frozenset
    score:float


def regions(g,controls):
    count=len(g.gates)
    edges=np.asarray(g.gates[g.n+1:],np.int32).reshape(-1,2)
    leaves=edges>>1
    outputs=np.asarray(g.out,np.int32)>>1
    for signals in controls:
        k=len(signals)
        check(2<=k<=9,'invalid cut')
        values=np.empty((count,1<<k),np.int32)
        tag=np.empty(count,np.int32)
        ok=library()(g.n,count,k,edges,np.asarray(signals,np.int32),values,tag)
        check(ok==1,'cofactor')
        # A maximal visible root has a consumer outside its cofactor network.
        hot=np.zeros(count,bool)
        hot[outputs]=True
        hot[leaves[tag[g.n+1:]<2]]=True
        roots=np.flatnonzero(hot&(tag==4))
        if not 3<=len(roots)<=512:continue
        data=values[roots].T.copy()
        useful=[]
        for j in range(k):
            if np.any(data!=data[np.arange(1<<k)^(1<<j)]):useful.append(j)
        if len(useful)<2:continue
        if len(useful)<k:
            data=data[[sum((r>>i&1)<<v for i,v in enumerate(useful)) for r in range(1<<len(useful))]]
            k=len(useful)
            signals=tuple(signals[i] for i in useful)
        ids=np.unique(data>>1)
        ids=ids[ids>0]
        check(0<len(ids)<=100000 and np.all((data>>1)<roots[None]),'non-causal residual')
        remap=np.zeros(count,np.int32)
        remap[ids]=np.arange(1,len(ids)+1,dtype=np.int32)
        table=Table(k,len(ids),np.ascontiguousarray(2*remap[data>>1]+(data&1)))
        # Count only gates collectible after all other fanouts, control
        # logic and boundary leaves are protected.
        roots=tuple(roots.tolist())
        rootset=set(roots)
        protected=set(outputs.tolist())|set(signals)|set(ids.tolist())
        for i in range(count-1,g.n,-1):
            if i in protected and i not in rootset:
                a,b=g.gates[i]
                protected.update((a>>1,b>>1))
        lost=frozenset(i for i in range(g.n+1,count) if i not in protected or i in rootset)
        if len(lost)<len(roots)*2:continue
        score=len(lost)-len(roots)
        yield Region(signals,roots,table,tuple(ids.tolist()),lost,score)


def choose(g,*,max_cuts=36,max_size=7,limit=6):
    cuts=discover(g,max_size)
    # Bound cofactoring work independently of requested candidate count.
    work=0
    candidates=[]
    for cut in cuts[:max_cuts]:
        work+=len(g.gates)*(1<<len(cut))
        if work>40000000:break
        candidates.append(cut)
    choices=sorted(regions(g,candidates),key=lambda r:(-r.score,len(r.controls),r.controls))
    used=set()
    result=[]
    for r in choices:
        if r.removed&used:continue
        used.update(r.removed)
        result.append(r)
        if len(result)>=limit:break
    return result,len(candidates)


def splice(g,regions,plans):
    """Insert individually proved vector implementations in topological order.

    Controls always use their original cones, even when the cone overlaps
    an earlier replacement. Leaves at a boundary must resolve to earlier
    wires. The enclosing module still needs an independent external proof.
    """
    dst=Graph(g.n)
    original=list(range(0,2*g.n+1,2))
    updated=original.copy()
    keep=set(i for r in regions for i in r.controls)
    for j in range(len(g.gates)-1,g.n,-1):
        if j in keep:
            a,b=g.gates[j]
            keep.update([a>>1,b>>1])
    for j,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        y=dst.AND(original[a>>1]^(a&1),original[b>>1]^(b&1)) if j in keep else None
        original.append(y)
    bindings={}
    for r,plan in zip(regions,plans,strict=True):
        alt=verify(r.table,emit(r.table,plan))
        cache={0:0}
        for v,j in zip(alt.out,r.roots,strict=True):
            check(j not in bindings,'duplicate root')
            bindings[j]=v,alt,r,cache
    def construct(lit,alt,r,cache):
        key=lit>>1
        if key in cache:return cache[key]^(lit&1)
        if key<=r.table.inputs:
            idx=r.leaves[key-1]
            check(idx<len(updated),'forward reference')
            signal=updated[idx]
        elif key<=alt.n:signal=original[r.controls[key-1-r.table.inputs]]
        else:
            left,right=alt.gates[key]
            signal=dst.AND(construct(left,alt,r,cache),construct(right,alt,r,cache))
        cache[key]=signal
        return signal^(lit&1)
    def move(lit):return updated[lit>>1]^(lit&1)
    for j,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        y=construct(*bindings[j]) if j in bindings else dst.AND(move(a),move(b))
        updated.append(y)
    dst.out=[move(lit) for lit in g.out]
    return dst.prune()


def load(file):
    raw=file.read_bytes()
    typ,_,n,_,m,_=raw.split(b'\n',1)[0].split()
    check(typ==b'aig','file type')
    return Graph.load(raw,int(n),int(m))


def panel(folder):
    from oracle import DP,greedy
    import time
    start=time.process_time()
    for file in sorted(folder.glob('*.aig')):
        g=load(file)
        begin=time.process_time()
        chosen,work=choose(g)
        score=[]
        for plan in [lambda r:uniform(len(r.controls)),lambda r:greedy(r.table.data)[1],
                     lambda r:DP(r.table.data).best[1]]:
            alt=splice(g,chosen,[plan(r) for r in chosen])
            score.append(alt.score())
        print(file.stem,work,[(len(r.controls),r.table.width,r.table.inputs,len(r.removed)) for r in chosen],
              g.score(),score,round(time.process_time()-begin,3),flush=True)
    print('cpu',time.process_time()-start)


if __name__=='__main__':panel(Path(sys.argv[1]))
