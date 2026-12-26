"""Propose previously absent shared functions by two-cell decomposition.

For each cut enumerate a library-realizable hidden variable. It may be
shared across different target cuts and may overlap another pin of the
outer gate. Canonicalize only inversion. Check the composition on *all*
rows including unreachable assignments. No input constraints are used.
"""
from actions import (Network, Move, library, truth, check, pins, INV, cpu, examples,
                     itertools, sys, Path, collections, lru_cache, Graph, cell)
from cost import Schedule


def substitute(table,columns,mask):
    # Compose a truth table by Shannon recursion over its variables.
    n=len(columns)
    if not table:return 0
    if table==(1<<(1<<n))-1:return mask
    high=1<<(n-1)
    low=table&((1<<high)-1)
    up=table>>high
    control=columns[-1]
    a=substitute(low,columns[:-1],mask)
    b=substitute(up,columns[:-1],mask)
    return (a&~control)|(b&control)


def essential(n,value):
    for k in range(n):
        if not ((value^(value>>(1<<k)))&~pins(n)[k]&((1<<(1<<n))-1)):return False
    return True


def normalize(k,v):
    flip=v^((1<<(1<<k))-1)
    return (v,0) if v<flip else (flip,1)


@lru_cache(None)
def variants(n,f):
    mask=(1<<(1<<n))-1
    ops=[]
    for phase in (0,1):
        for signs,cost,name,perm in library().get((n,f^(mask*phase)),()):
            ops.append((cost,phase,name,tuple(j*2+signs[j] for j in perm)))
    return tuple(sorted(ops))


def build(f,inputs):
    return [Move(name,phase,tuple(inputs[t//2]^(t&1) for t in perm),area)
            for area,phase,name,perm in variants(len(inputs),f)]


@lru_cache(None)
def catalogue(n,overlap):
    """Return every two-cell decomposition in the declared action space."""
    check(n in (3,4,5) and overlap in (0,1),'width')
    axes=pins(n)
    universe=set(axes)
    mask=(1<<(1<<n))-1
    menu=collections.defaultdict(set)
    by_size={k:sorted({normalize(k,t)[0] for count,t in library() if count==k}) for k in (2,3,4)}
    for k in range(2,min(4,n-1)+1):
        for which in itertools.combinations(range(n),k):
            other=universe-set(which)
            innerpins=tuple(axes[j] for j in which)
            for fi in by_size[k]:
                implied=substitute(fi,innerpins,mask)
                for shared in ((),*((j,) for j in which)) if overlap else ((),):
                    rest=tuple(sorted(other.union(shared)))
                    width=len(rest)+1
                    if width>4:continue
                    args=(implied,)+tuple(axes[j] for j in rest)
                    for fo in by_size[width]:
                        value,flip=normalize(n,substitute(fo,args,mask))
                        if not value:continue
                        out=fo^(((1<<(1<<width))-1) if flip else 0)
                        area=variants(k,fi)[0][0]+variants(width,out)[0][0]
                        menu[value].add((area,which,fi,rest,out))
    return {t:tuple(sorted(row)) for t,row in menu.items() if essential(n,t)}


def boundaries(g,width,cap):
    cuts=[((),)]
    for i in range(1,len(g.gates)):
        if i<=g.n:
            cuts.append(((i,),))
            continue
        a,b=g.gates[i]
        unions={tuple(sorted(set(x).union(y))) for x in cuts[a>>1] for y in cuts[b>>1]}
        ranked=sorted((x for x in unions if 2<=len(x)<=width),key=lambda x:(len(x),-sum(x),x))
        direct=tuple(sorted((a>>1,b>>1)))
        check(direct in ranked,'non-AND')
        valid=[direct]+[x for x in ranked if x!=direct][:cap-1]
        cuts.append(((i,),*valid))
        for leaves in valid:
            yield i,leaves,truth(g,i,leaves)[0]


def extend(a,*,width=4,cap=24,overlap=1,per_cut=8,per_node=12,per_signal=2):
    """Retain base actions, add shared invented literals in topological order.

    Prefer a reusable definition to a one-use alternative. Limits only
    constrain exploration. They play no role in the equivalence proof.
    """
    check(3<=width<=5 and 0<per_cut<=256 and 0<per_node<=256 and
          0<per_signal<=16 and 0<cap<=128,'structure limits')
    g=a.g
    candidates=collections.defaultdict(set)
    seen={}
    uses=collections.defaultdict(set)
    counter=collections.Counter()
    for i,leaves,t in boundaries(g,width,cap):
        n=len(leaves)
        f,inv=normalize(n,t)
        seen.setdefault((leaves,f),2*i+inv)
        if n<3:continue
        menu=catalogue(n,overlap).get(f,())
        if not menu:continue
        counter['matched']+=1
        for estimate,which,inner,rest,outer in menu[:per_cut]:
            key=(tuple(leaves[j] for j in which),inner)
            residual=tuple(leaves[j] for j in rest)
            if inv:outer^=(1<<(1<<(len(rest)+1)))-1
            candidates[i].add((estimate,key,residual,outer))
            uses[key].add(i)
    # Select templates before materialization. Even a three-pin template
    # may have a large set of phase and polarity realizations.
    def score(item):
        area,key,residual,outer=item
        support=len(uses[key])
        cost=variants(len(key[0]),key[1])[0][0]
        return (area-cost+cost/support,-support,area,key,residual,outer)
    b=Network.__new__(Network)
    b.input=a.input
    b.output=a.output
    b.source=a.source
    b.choices=[[]]
    b.seed=[0]
    b.aux=set()
    b.added={}
    translate={0:0}
    virtual={}
    def rename(t):return 2*translate[t>>1]+(t&1)
    for i in range(1,a.n):
        queue=[]
        creates=0
        for _,key,residual,outer in sorted(candidates.get(i,()),key=score):
            if len(queue)>=per_node:break
            anchor=seen.get(key)
            if anchor is not None and (anchor>>1)<i:
                edge=rename(anchor)
            elif key in virtual:edge=virtual[key]
            else:
                if creates>=per_signal:continue
                inputs=[2*translate[j] for j in key[0]]
                moves=build(key[1],inputs)
                check(moves,'unencodable virtual signal')
                edge=2*len(b.choices)
                b.aux.add(edge>>1)
                b.choices.append(moves)
                b.seed.append(0)
                virtual[key]=edge
                creates+=1
            inputs=[edge,*[2*translate[j] for j in residual]]
            for move in build(outer,inputs):
                if move not in queue:queue.append(move)
                if len(queue)>=per_node:break
        basis=[m._replace(pins=tuple(map(rename,m.pins))) for m in a.choices[i]]
        choices=basis+[m for m in queue if m not in basis]
        translate[i]=len(b.choices)
        if len(basis)<len(choices):b.added[len(b.choices)]=len(basis)
        b.choices.append(choices)
        b.seed.append(a.seed[i])
    b.roots=tuple(map(rename,a.roots))
    b.n=len(b.choices)
    b.count=sum(map(len,b.choices))
    check(b.walk(b.seed)[0]==a.walk(a.seed)[0],'seed changed')
    counter.update(nodes=b.n,definitions=len(b.aux),owners=len(b.added),alternatives=b.count-a.count)
    return b,dict(counter)


def usage(a,plan):
    _,ref=a.walk(plan)
    active={j for j in range(1,a.n) if ref[2*j]+ref[2*j+1]}
    virtual=active&a.aux
    return dict(invented=len(virtual),reused=sum(ref[2*j]+ref[2*j+1]>1 for j in virtual),
                new_actions=sum(j in active and plan[j]>=base for j,base in a.added.items()))


def pilot(db,count,overlap=1):
    t=cpu()
    total=collections.Counter()
    for i,((seed,_),_,_,net) in enumerate(itertools.islice(examples(db,'train'),count),1):
        a=Network(net)
        b,info=extend(a,overlap=overlap)
        x,cost0=Schedule(a).teacher(801+seed,walks=12)
        y,cost1=Schedule(b).teacher(801+seed,walks=12)
        total.update(info)
        total.update(usage(b,y))
        total.update(source=a.source,base=cost0['teacher'],expanded=cost1['teacher'],
                     wins=int(cost1['teacher']<cost0['teacher']),losses=int(cost1['teacher']>cost0['teacher']))
        if i<=3 or i%32==0:print(i,dict(total),round(cpu()-t,3),flush=True)
    print('aggregate',dict(total),round(cpu()-t,3))


if __name__=='__main__':pilot(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
