"""Discover bounded finite-state windows on a complete combinational graph.

No functionality is assumed from a port name. Every selected window has
an exact BDD audit on all its input values. The caller is still obliged
to prove the final source and both implementations independently.
"""
from programs import generate,Universe,code as synthesis,raw,sha,require,Path,Counter,time
from residual_states import Graph,extract,digest,dataclass
from compiler import Compiler
from collections import defaultdict


def code():
    engine=Path(__file__).parents[2]/'forge/agent'
    return sha(Path(__file__).read_bytes()+synthesis().encode()+b''.join(
        (engine/k).read_bytes() for k in ('graph.py','passes.py','compiler.py')))


def support(g):
    deps=[0]+[1<<i for i in range(g.n)]
    for x,y in g.gates[g.n+1:]:deps.append(deps[x>>1]|deps[y>>1])
    return [deps[id>>1] for id in g.out]


def copy_into(g,out,pins,outputs):
    values=[0]+list(pins)
    require(len(values)==g.n+1,'boundary')
    def wire(z):
        q=values[z>>1]
        require(q is not None,'incomplete remap')
        return q^(z&1)
    for x,y in g.gates[g.n+1:]:
        if values[x>>1] is None or values[y>>1] is None:values.append(None)
        else:values.append(out.AND(wire(x),wire(y)))
    return [wire(g.out[i]) for i in outputs]


def orders(pins,ports,direction):
    local={v:j+1 for j,v in enumerate(pins)}
    at=1
    words=[]
    tags=[]
    for port in ports.values():
        if port['direction']!='input':continue
        n=len(port['bits'])
        a=[local[k] for k in range(at,at+n) if k in local]
        at+=n
        if direction=='reverse':a.reverse()
        if len(a)>=6 and 2*len(a)>=n:words.append(a)
        else:tags.extend(a)
    require(sum(map(len,words))+len(tags)==len(local),'incomplete pin order')
    symbols=[]
    for i in range(max(map(len,words),default=0)):
        group=[v[i] for v in words if len(v)>i]
        symbols.extend(tuple(group[j:j+2]) for j in range(0,len(group),2))
    controls=[(x,) for x in tags]
    seen=set()
    for blocks in (controls+symbols,symbols+controls):
        if not blocks:continue
        for grouped in (tuple(blocks),tuple((x,) for s in blocks for x in s)):
            if grouped not in seen:
                seen.add(grouped)
                yield grouped


@dataclass
class Region:
    ports:tuple
    inputs:tuple
    reference:Graph
    chain:object
    order:int


def identify(g,ids,signals,ports,direction,width,stats,orders_limit=2):
    inputs=tuple(1+j for j in range(g.n) if signals>>j&1)
    if not 4<=len(inputs)<=192:return
    base=Graph(len(inputs))
    pins=[None]*g.n
    for j,idx in enumerate(inputs):pins[idx-1]=2*j+2
    base.out=copy_into(g,base,pins,ids)
    base=base.prune()
    if len(base.gates)-base.n-1<6:return
    for j,order in enumerate(orders(inputs,ports,direction)):
        if j>=orders_limit:break
        stats.update(orders=1)
        try:chain=extract(base,order,width,node_cap=30000)
        except ValueError as e:
            if str(e) not in ('state cap','operation cap','decision node cap'):raise
            stats[str(e)]+=1
            continue
        return Region(tuple(ids),inputs,base,chain,j)


def regions(g,ports,*,direction='forward',width=8,cap=12,attempts=32,max_outputs=128):
    require(direction in ('forward','reverse') and 2<=width<=10 and 0<cap<=64,'region bounds')
    working=support(g)
    status=Counter()
    found=[]
    pending=[tuple(range(len(working)))]
    while pending and len(found)<cap and status['calls']<attempts:
        ids=pending.pop()
        z=0
        for k in ids:z|=working[k]
        if not z:continue
        if len(ids)<=max_outputs:
            status['calls']+=1
            region=identify(g,ids,z,ports,direction,width,status)
            if region is not None:
                found.append(region)
                continue
        if len(ids)<=1:continue
        # Split the closest supports into two subgroups. A fixed tie
        # rule keeps the attempt schedule independent of the network.
        first=ids[0]
        last=max(ids,key=lambda i:((working[first]^working[i]).bit_count(),i))
        if working[first]==working[last]:
            a=ids[:len(ids)//2];b=ids[len(ids)//2:]
        else:
            a=[];b=[]
            for i in ids:
                x=(working[i]^working[first]).bit_count()
                y=(working[i]^working[last]).bit_count()
                (a if (x,len(a))<=(y,len(b)) else b).append(i)
        require(len(a)>0 and len(b)>0 and len(a)+len(b)==len(ids),'partition')
        pending.extend((tuple(b),tuple(a)))
    return found,dict(status,selected=len(found),covered=sum(len(r.ports) for r in found))


def rewrite(g,parts,role,net,limit=1,bias=0.,seed=439,conservative=False):
    tick=time.process_time()
    out=Graph(g.n)
    wires=[2*i for i in range(1,g.n+1)]
    out.out=copy_into(g,out,wires,range(len(g.out)))
    occupied=set()
    changes=[]
    for r in parts:
        source=r.reference
        new,receipt=generate(r.chain,role,net=net,bias=bias,limit=limit,seed=seed)
        u=Universe(r.chain.order,cap=200000)
        require(u.load(new)==u.load(source),'window truth mismatch')
        require(not occupied.intersection(r.ports),'overlapping destinations')
        occupied.update(r.ports)
        take=not conservative or new.score()<source.score()
        if take:
            values=copy_into(new,out,[wires[i-1] for i in r.inputs],range(len(new.out)))
            for k,q in zip(r.ports,values,strict=True):out.out[k]=q
        changes.append(dict(index=list(r.ports),signature=digest(r.chain),states=r.chain.sizes,
                          order=r.order,source=len(source.gates)-source.n-1,take=take,decisions=receipt))
    out=out.prune()
    return out,dict(cpu=time.process_time()-tick,edits=changes,outputs=len(occupied),hash=sha(out.binary()),
                   before=len(g.gates)-1-g.n,after=len(out.gates)-1-out.n)


def circuit(module):
    return Compiler(module).run()

