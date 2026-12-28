"""Build complete coded addition and compare networks from learned prices.

Contrast four causal stages independently: the data program, the shape
of the prefix DAG, its symbolic encoding and the gate implementation
of each local composition. A model only sees the current subproblem.
"""
from spans import (condition,fragments,solve,best,execution,costs,construct,organize,
           Path,Control,Graph,ports,require,sha,raw,Counter,circuit,base,
           synthesize,cpu,itertools,dataclass,json,library,materialize,load,
           equivalence,random,argparse,code as topology)
from lattice import lut
from potentials import (positions,bank,torch,Intervals,restore,decode,np,code as scoring)
from minsum import static,solve as optimize
from atlas import read,choose,code as neural
from experiments import cells
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+(topology()+scoring()+neural()).encode())


def representative(n):
    width=max(2,min(n,4))
    bins=[width]*(n//width)+([n%width] if n%width else [])
    return organize(construct(bins))


@torch.no_grad()
def prices(net,block,n,style=0,delay=0.):
    # Average context vectors at the two roles in a regular four-wide
    # reference. This commits the prices *before* optimizing the geometry.
    # The resulting DP is exact only for that projected cost model.
    result=costs(style)
    if net is None:return result
    w=representative(n)
    context=net.context(torch.from_numpy(positions(w,block)))
    left=context[:w.latent].mean(0)
    right=context[w.latent:].mean(0)
    features,prior=bank(style)
    tensors=net.templates(features)
    for label in result:
        k=label[0]*100+label[1]*10+label[2]
        y=(tensors[k]*(right if label[2]==9 else left)).sum(1)+prior[k]*net.gain[0]
        result[label]=float(y[0]+y[1]*delay)
    require(all(np.isfinite(v) for v in result.values()),'bad price')
    return result


def generate(n,block,model,deadline=32,length=9,style=0,delay=0.,alphabet=tuple(range(9))):
    tau=condition(block)
    cost=prices(model,block,n,style,delay)
    all_segments=fragments(tau[:2],cost,min(length,n),alphabet,style)
    frontier=solve(n,tau[2],all_segments)
    item=best(frontier,deadline)
    w,program=item.program()
    require(execution(w,program,tau,style)==(item.finish,item.peak),'wrong program')
    return w,program,dict(peak=item.peak,finish=item.finish,frontier=len(frontier),
                   groups=item.groups,estimate=item.cost,target=deadline)


def decode_fixed(w,block,model,delay=0.):
    if model is not None:return decode(model,w,block,delay=delay)
    return optimize(static(w,delay),w.latent,cap=4)


def writer(path,criterion='size'):
    proposals,record=read(path)
    replacements={}
    for k,q in proposals.items():
        f=choose(q,criterion)
        original=synthesize(*k)
        if f is not None and (f.size,f.depth)<(original.size,original.depth):
            replacements[k]=f
    return replacements,record


def decode_gates(g,start,p,v,w,program,override,style=0):
    if not override:return w.decode(g,start,p,v,program,style),[]
    nodes=[(start,0)]+list(zip(p,v,strict=True))
    changed=[]
    for label,(a,b) in zip(w.tokenization(program),w.edges,strict=True):
        cell=override.get(label)
        if cell is None:cell=synthesize(*label,style)
        else:changed.append(label)
        nodes.append(cell.apply(g,nodes[a]+nodes[b]))
    return [start]+[nodes[i][0] for i in w.outputs],changed


def apply(block,ctrl,ops,w,program,override=None,extra=None,style=0):
    g=ctrl.g
    p,v,z=ctrl.column(block.cols,ops)
    first=ctrl.signal(block.initial)
    c,changed=decode_gates(g,first,p[:-1],v[:-1],w,program,override,style)
    gate=ctrl.signal(block.gate) if extra is None else ctrl.choose(
               a*t for a,t in zip(extra,block.gate,strict=True))
    enabled=ctrl.signal(block.enable)
    result=[g.AND(gate,g.XOR(t,g.AND(enabled,i))) for t,i in zip(z,c,strict=True)]
    if any(x is not None for x in block.terminal):
        state=(ops[0][-1],ops[1][-1],c[-1])
        final=ctrl.choose(lut(g,t,state) if t is not None else 0 for t in block.terminal)
        result[0]=g.OR(result[0],final)
    return result,c,changed


def build(block,w,program,override=None,style=0):
    m=(len(block.initial)-1).bit_length()
    n=w.length+1
    a,b,c=ports(m,n)
    g=Graph(m+2*n)
    ctrl=Control(g,[2*j for j in c])
    xs=tuple([2*j for j in row] for row in (a,b))
    g.out,_,used=apply(block,ctrl,xs,w,program,override,style=style)
    return g.prune(),used


def test(a):
    torch.set_num_threads(1)
    b=load(a.book)
    lib=library()
    model,_=restore(a.model)
    table,_=writer(a.writer) if a.writer else (None,None)
    t=cpu()
    totals=Counter()
    freq=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        block=materialize(r,lib)
        n=r['width']-1
        graph={}
        track={}
        for k,net in [('static',None),('trained',model)]:
            for kind in ('fixed','joint'):
                if kind=='fixed':
                    w=organize(base(n,'bk'))
                    plan,info=decode_fixed(w,block,net)
                else:w,plan,info=generate(n,block,net)
                h,unused=build(block,w,plan)
                require(not unused and h.binary()==circuit(w,plan,block).binary(),'emitter')
                graph[sha(h.binary())]=h
                u,used=build(block,w,plan,table)
                graph[sha(u.binary())]=u
                track[k,kind]=w,plan
                totals.update(used=len(used),edits=int(u.binary()!=h.binary()),trials=1,
                           **{k+'.'+kind:h.score()[0]})
                if net:freq.update(plan)
        for name in ('fixed','joint'):
            x,y=track['static',name]
            u,v=track['trained',name]
            totals.update({name+'.changed':int((x,y)!=(u,v)),name+'.geometry':int(x!=u)})
        totals.update(n=1,nodes=equivalence(r,graph),graphs=len(graph))
        if i in (0,3,11) or (i+1)%24==0:print(i,dict(totals),dict(freq),round(cpu()-t,3),flush=True)
    print('pass',dict(totals),dict(freq),cpu()-t)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('book','model'):p.add_argument(k,type=Path)
    p.add_argument('--writer',type=Path)
    p.add_argument('--end',type=int,default=24)
    test(p.parse_args())
