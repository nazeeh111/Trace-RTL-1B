"""Generate common three-output circuits with uncommitted response rows.

The data order and operand choices are free. A binary instruction may
read a preceding output. Each mode must admit a triple of four-bit
operation tables. Filtering a set of allowed tables constrains all
modes at once, but allows each mode to choose a different response.
The filter ordering is heuristic. Every program is checked exactly.
"""
from matrix import (sys,Path,require,sha,raw,Graph,Problem,time,cpu,json,Counter,itertools,
              lru_cache,dataclass,variable,bindings,build,proof,library,validate,
              codes,members,write,argparse,code as interface,parts,semantic,op,flip)
import numpy as np
import ctypes as C


def code():
    p=Path(__file__)
    return sha(p.read_bytes()+p.with_suffix('.cpp').read_bytes()+interface().encode())


def diagrams():
    for chain in itertools.permutations(range(3)):
        a,b,c=chain
        for y in itertools.combinations([0,1,a+2],2):
            for z in itertools.combinations(sorted([0,1,a+2,b+2]),2):
                yield ((a,0,1),(b,*y),(c,*z))


WIRES=tuple(diagrams())
ORDERS=tuple(itertools.permutations(range(3)))


@lru_cache(None)
def construct():
    f=C.CDLL(str(Path(__file__).with_name('_capability.so'))).construct
    f.restype=C.c_int
    f.argtypes=[C.c_int]*4+[C.c_void_p]*6
    return f


@lru_cache(12)
def index(lib):
    return tuple(sorted(lib.bank,key=lambda u:(lib.known[u],u.bit_count(),u)))


def mask(c):
    a,b=c
    return sum(1<<t for t in range(16) if not (t&a or ~t&b))


def apply(t,a,b):
    p=(~a if t&1 else 0)|(a if t&2 else 0)
    q=(~a if t&4 else 0)|(a if t&8 else 0)
    return 15&((p&~b)|(q&b))


def legal(choices,diagram,sets,key):
    x=[10,12,0,0,0]
    for j,(v,a,b) in enumerate(diagram):
        t=(key>>(4*j))&15
        if not (sets[j]>>t&1):return False
        x[v+2]=apply(t,x[a],x[b])
    return all(m>>z&1 for z,m in zip(x[2:],choices,strict=True))


@dataclass(frozen=True,slots=True)
class Plan:
    wire:int
    order:int
    masks:tuple
    assigned:tuple
    multiplicity:tuple
    prices:tuple
    depth:tuple

    def evaluate(self,roles,lib,replace=None):
        m=(len(roles)-1).bit_length()
        require(1<<m==len(roles),'control table')
        cols=[variable(0),variable(1),None,None,None]
        ts=replace if replace is not None else [self.assigned[k] for k in roles]
        for j,(t,a,b) in enumerate(WIRES[self.wire]):
            vec=tuple((v>>(j*4))&15 for v in ts)
            require(all(self.masks[j]>>v&1 for v in vec),'capability changed')
            cols[t+2]=lib.lower(vec,m,(cols[a],cols[b]))
        return tuple(cols[2:])

    def reward(self,weight=0):
        return sum(self.prices)+weight*(self.depth[0]+self.depth[1]+max(self.depth)*.2)


def demands(modes):
    all_=tuple(tuple(map(mask,r)) for r in codes(modes))
    ids={t:i for i,t in enumerate(sorted(set(all_)))}
    return tuple(ids),tuple(ids[t] for t in all_)


def chart(choices,lib=None,subsets=None,orderings=None,test=False):
    lib=lib or library()
    inputs=np.asarray(choices,dtype=np.uint16)
    use=list(subsets) if subsets is not None else list(range(len(WIRES)))
    orders=list(orderings) if orderings is not None else list(range(len(ORDERS)))
    wire=np.array([WIRES[k] for k in use],np.int32)
    order=np.array([ORDERS[k] for k in orders],np.int32)
    bank=np.asarray(index(lib),np.uint16)
    n=len(inputs)
    sizes=(len(wire),len(order))
    sol=np.full((*sizes,3+n),-1,dtype=np.int32)
    totals=np.zeros((*sizes,n),np.uint32)
    require(inputs.shape==(n,3) and inputs.flags.c_contiguous,'constraints')
    count=construct()(n,len(wire),len(bank),len(order),
                   *(a.ctypes.data for a in (inputs,wire,bank,order,sol,totals)))
    require(count>0 and count==int((sol[:,:,0]>=0).sum()),'program generation '+str(count))
    seen=set()
    for i,k in zip(*np.where(sol[:,:,0]>=0),strict=True):
        rec=sol[i,k].tolist()
        j=use[i]
        masks=tuple(int(bank[s]) for s in rec[:3])
        assigned=tuple(rec[3:])
        token=j,masks,assigned
        if token in seen:continue
        seen.add(token)
        if test:
            require(all(legal(r,WIRES[j],masks,x) for r,x in
                        zip(choices,assigned,strict=True)),'native row violated')
        pr=tuple(lib.known[s] for s in masks)
        depth=[0]*5
        for g,(t,a,b) in enumerate(WIRES[j]):
            depth[t+2]=max(depth[a],depth[b])+pr[g]
        yield Plan(j,orders[k],masks,assigned,tuple(totals[i,k].tolist()),pr,tuple(depth[2:]))


def programs(modes,lib,weight=0,test=False):
    choices,roles=demands(modes)
    plans=list(chart(choices,lib,test=test))
    return sorted(plans,key=lambda r:(r.reward(weight),sum(r.depth),r.wire,r.order)),roles


def unique(candidates,roles,lib,modes,take):
    seen=set()
    for z in candidates:
        x=z.evaluate(roles,lib)
        if x in seen:continue
        validate(modes,x)
        seen.add(x)
        yield z,x
        if len(seen)>=take:return


def run(a):
    from interventions import outcome
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    for key,src in members(a):
        task=Problem(src)
        start=cpu()
        record=dict(version=code(),sha=sha(src),choices={})
        pool={}
        for slot in a.phase:
            modes=tuple(bindings(z,slot) for z in task.mode)
            tick=cpu()
            plans,roles=programs(modes,lib,weight=a.weight,test=True)
            print(key,slot,len(plans),len(set(roles)),round(cpu()-tick,3),
                  Counter(sum(t.prices) for t in plans),flush=True)
            for idx,(plan,signals) in enumerate(unique(plans,roles,lib,modes,a.take)):
                print('expr',slot,idx,plan.wire,plan.prices,plan.depth,signals,flush=True)
                for tree,method in itertools.product(a.tree,a.method):
                    g=build(task,modes,signals,tree,method)
                    h=sha(g.binary())
                    if h in pool:continue
                    tag=f'{slot}_{idx}_{tree}_{method}'
                    record['choices'][tag]=dict(graph=h,size=g.score(),formula=signals,decision={k:getattr(plan,k) for k in plan.__slots__})
                    if a.prove:record['choices'][tag]['bdd']=proof(task,g)
                    pool[h]=g
                    print('circuit',tag,h[:10],g.score(),flush=True)
        print('generated',len(pool),cpu()-start,flush=True)
        if a.measure:
            results={}
            for j in range(0,len(pool),8):
                results.update(outcome({k:pool[k] for k in list(pool)[j:j+8]}))
                record['metrics']=results
                for k in list(pool)[j:j+8]:
                    v=results[k]
                    print('map',k[:10],v.get('area'),v.get('slack'),v.get('error'),flush=True)
                write(a.out/(key+'.json'),record)
        record.update(cpu=cpu()-start)
        write(a.out/(key+'.json'),record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--field',action='store_true')
    p.add_argument('--phase',nargs='+',type=int,default=[0])
    p.add_argument('--weight',type=float,default=0.)
    p.add_argument('--tree',nargs='+',default=['linear','bk'])
    p.add_argument('--method',nargs='+',default=['mux'])
    p.add_argument('--take',type=int,default=5)
    for k in ('prove','measure'):p.add_argument('--'+k,action='store_true')
    p.set_defaults(lane=0,lanes=1)
    run(p.parse_args())
