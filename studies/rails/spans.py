"""Generate geometry and interval codes together with a max-plus compiler.

An action appends an arbitrary chain of unanchored prefix summaries
and an output combiner at every position. Every link can change the
representation of its summary. For fixed per-link prices, a shared
operand arrival pair and an output deadline, compute the cost frontier
without having to enumerate the exponentially many partitions.

The delay law is the depth of the local AND implementations. It excludes
fanout, loads, mapper changes and routing. Its predictions guide proposals.
"""
from lattice import (Path,CODES,OUTPUT,sha,raw,require,dataclass,synthesize,organize,
            lru_cache,itertools,np,Counter,cpu,Graph,base,ports,Control,Block,
            materialize,circuit,load,library,equivalence,time,json,random,argparse,
            code as backend)
from chunks import construct


def code():return sha(Path(__file__).read_bytes()+backend().encode())


@lru_cache(None)
def offsets(cell):
    # Longest path from each input to each root, including shared nodes.
    none=-1000000
    paths=[(none,)*4]+[tuple(0 if k==i else none for k in range(4)) for i in range(4)]
    for a,b in cell.program:
        paths.append(tuple(max(v,w)+1 for v,w in zip(paths[a//2],paths[b//2],strict=True)))
    return tuple(paths[r//2] for r in cell.roots)


def arrival(paths,terms):
    return tuple(max(u+v for u,v in zip(row,terms,strict=True)) for row in paths)


def condition(block):
    m=(len(block.initial)-1).bit_length()
    a,b,c=ports(m,1)
    g=Graph(m+2)
    ctrl=Control(g,[2*j for j in c])
    p,v,z=ctrl.column(block.cols,([2*a[0]],[2*b[0]]))
    initial=ctrl.signal(block.initial)
    return tuple(g.level[k//2] for k in (p[0],v[0],initial,z[0]))


@dataclass(frozen=True,slots=True)
class Fragment:
    cost:float
    code:int
    first:int
    second:int
    sequence:tuple
    data:int
    start:int
    peakdata:int
    peakstart:int

    def order(self):
        return self.cost,self.first,self.second,self.data,self.start,self.peakdata,self.peakstart

    def finish(self,when):
        return max(self.data,self.start+when),max(self.peakdata,self.peakstart+when)


def dominates(a,b):
    return all(i<=j for i,j in zip(a.order(),b.order(),strict=True))


def keep(items,extend):
    # Before extension, retain the same terminal symbol, both arrival
    # times and peak requirements. On a completed fragment the terminal
    # symbol can be forgotten, as only a concrete carry escapes.
    results=[]
    for item in sorted(items,key=Fragment.order):
        if extend:
            dominated=any(k.code==item.code and dominates(k,item) for k in results)
        else:
            dominated=any(k.cost<=item.cost and k.data<=item.data and k.start<=item.start and
                   k.peakdata<=item.peakdata and k.peakstart<=item.peakstart for k in results)
        if not dominated:results.append(item)
    return results


def costs(style=0):
    result={}
    for i in range(9):
        for k in range(9):result[i,0,k]=synthesize(i,0,k,style).size
        result[9,i,9]=synthesize(9,i,9,style).size
    return result


def fragments(incoming,prices,maximum,alphabet=tuple(range(9)),style=0,pareto=True):
    a,b=incoming
    last=[]
    output=[]
    for width in range(1,maximum+1):
        offers=[]
        for item,k in [(None,0)] if width==1 else itertools.product(last,alphabet):
            if item is None:
                first,second=a,b
                seq=()
                value=0.
            else:
                op=item.code,0,k
                first,second=arrival(offsets(synthesize(*op,style)),(item.first,item.second,a,b))
                seq=item.sequence+(k,)
                value=item.cost+prices[op]
            query=9,k,9
            row=offsets(synthesize(*query,style))[0]
            data=max(first+row[2],second+row[3])
            start=row[0]
            require(start>=0 and data>=0,'nonessential input')
            offers.append(Fragment(value+prices[query],k,first,second,seq,data,start,
                        max(item.peakdata,data) if item else data,
                        max(item.peakstart,start) if item else start))
        last=keep(offers,True) if pareto else offers
        output.append(keep(last,False) if pareto else last)
    return output


@dataclass(frozen=True,slots=True)
class Assignment:
    cost:float
    finish:int
    peak:int
    groups:tuple

    def program(self):
        sizes=tuple(1+len(g) for g in self.groups)
        w=organize(construct(sizes))
        places={}
        begin=1
        for group in self.groups:
            for j,x in enumerate(group,begin+1):places[begin,j]=x
            begin+=1+len(group)
        return w,tuple(places[t] for t in w.cells[:w.latent])


def solve(n,initial,menu,prune=True):
    starts=[[Assignment(0.,initial,initial,())]]
    for i in range(1,n+1):
        offers=[]
        for width,variants in enumerate(menu[:i],1):
            for prefix,v in itertools.product(starts[i-width],variants):
                end,peak=v.finish(prefix.finish)
                offers.append(Assignment(prefix.cost+v.cost,end,max(prefix.peak,peak),
                                       prefix.groups+(v.sequence,)))
        if prune:
            front=[]
            for t in sorted(offers,key=lambda t:(t.cost,t.finish,t.peak,t.groups)):
                if not any(q.finish<=t.finish and q.peak<=t.peak for q in front):front.append(t)
            offers=front
        starts.append(offers)
    return starts[-1]


def best(front,target):
    return min(front,key=lambda t:(max(0,t.peak-target),t.cost,t.peak,t.finish,t.groups))


def execution(w,tokens,times,style=0):
    p,v,init,_=times
    states=[(init,0)]+[(p,v)]*w.length
    for triple,links in zip(w.tokenization(tokens),w.edges,strict=True):
        i,j=links
        states.append(arrival(offsets(synthesize(*triple,style)),states[i]+states[j]))
    outputs=[states[i][0] for i in w.outputs]
    return outputs[-1],max(outputs+[init])


def test(a):
    b=load(a.book)
    lib=library()
    rng=random.Random(5791)
    t=cpu()
    totals=Counter()
    for i,row in enumerate(b['parts']['train'][:a.end]):
        block=materialize(row,lib)
        times=condition(block)
        n=row['width']-1
        prices=costs()
        if i%2:prices={k:float(v)+rng.uniform(-1.,2.) for k,v in prices.items()}
        menu=fragments(times[:2],prices,a.span)
        front=solve(n,times[2],menu)
        pool={}
        for q in front:
            w,x=q.program()
            require(execution(w,x,times)==(q.finish,q.peak),'path mismatch')
            require(abs(sum(prices[t] for t in w.tokenization(x))-q.cost)<1.e-6,'cost mismatch')
            g=circuit(w,x,block)
            pool[sha(g.binary())]=g
        if i<4:
            # Small exact check against exhaustive circuit enumeration.
            codes=(0,1,4)
            short=solve(6,times[2],fragments(times[:2],prices,4,codes))
            all_=solve(6,times[2],fragments(times[:2],prices,4,codes,pareto=False),prune=False)
            for d in range(4,25):
                r=best(short,d)
                s=best(all_,d)
                require((r.cost,r.peak)==(s.cost,s.peak),'discarded useful program')
                totals.update(exhaustive=1)
        totals.update(n=1,nodes=equivalence(row,pool),circuits=len(pool),
               alternatives=sum(map(len,menu)),fast=min(r.peak for r in front))
        if i in (0,3,7) or (i+1)%12==0:print(i,dict(totals),round(cpu()-t,3),flush=True)
    print('pass',dict(totals),cpu()-t)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--end',type=int,default=24)
    p.add_argument('--span',type=int,default=9)
    test(p.parse_args())
