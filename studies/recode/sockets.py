"""Jointly invent two internal wires with the surrounding circuit fixed.

An instruction may be renamed only on pins internal to a replacement.
The same name must work on all four input pairs of the slice. Every old
consumer of each socket observes the same replacement. Test the reachable
carry states and every output on the fully reassembled circuit.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
sys.path.insert(0,str(STUDIES/'closure'))
from commission import (Extended,Generator,worker,torch,sha,raw,np,read,restore,library,require,
    Path,json,Counter,random,cpu,time,argparse,resource,db_open,fetch,stamp,gc,zlib,
    outcome,validate,reference,all_codes,arm,code as compiler)
from complete_pair import (PATHS,reduce_problem,inspect,table,material,pack,parts,variable,
                           scalar,basis,composition)
from symbols import op,flip
sys.path.insert(0,str(STUDIES/'rewiring'))
from schema import transform,Network,FEES,AND,XOR,MUX
from itertools import combinations,permutations
from dataclasses import dataclass
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+compiler().encode()+
        (STUDIES/'rewiring/schema.py').read_bytes())


def coordinates(block):
    return sha(raw((block.encoding,block.decoder.state(),block.cols,block.witness)))


def simulate(opid,a,b,c):
    if opid==AND:return a&b
    if opid==XOR:return a^b
    if opid==MUX:return (~a&b)|(a&c)
    raise ValueError('unknown gate')


def encode(m,net,pins):
    return [scalar(0),variable(0),variable(1),*map(scalar,pins)]


def propagate(net,wire,full,holes,expressions=False):
    def get(j):
        v=wire[j>>1]
        return v if j%2==0 else flip(v,full) if expressions else v^full
    for k,a,b,c in net.rows:
        if len(wire) in holes:
            v=holes[len(wire)]
        elif expressions:
            v=op(('and','xor','mux')[k],full,get(a),get(b),get(c) if k==MUX else None)
        else:v=simulate(k,get(a),get(b),get(c))
        wire.append(v)
    return tuple(get(j) for j in net.outs)


def match(masks,pair3,full):
    # masks[v] is the set of rows permitting response v.
    x,y,z=pair3
    visible=0
    for i,v in enumerate(masks):
        visible|=v&(x if i&1 else x^full)&(y if i&2 else y^full)&(z if i&4 else z^full)
    return visible


@dataclass
class Cell:
    task:object
    block:object
    price:list
    net:Network
    pins:tuple
    wires:list
    masks:tuple
    m:int
    offset:int
    count:int
    full:int
    values:list

    @classmethod
    def from_design(cls,ctx,block,record):
        task=ctx.tasks[block.encoding]
        rel=task.rel
        m=rel.m
        _,_,labels=task.run([record['index']],[PATHS[record['command']]])
        masks=tuple(int(labels[0,i,block.witness[i]]) for i in rel.indices)
        allowed=tuple(pack((v>>(8*j+r))&1 for v in masks for j in range(4)) for r in range(8))
        graph,pins=transform(block.cols,m)
        wire=encode(m,graph,pins)
        full=(1<<(4<<m))-1
        high=basis(m)[0]
        values=[table(e,m) for e in wire]
        pair3=propagate(graph,values,full,{})
        same=propagate(graph,wire,high,{},True)
        require(all(table(e,m)==v==table(s,m) for e,v,s in zip(block.cols,pair3,same,strict=True)),
                 'original network mismatch')
        require(match(allowed,pair3,full)==full,'unproved entry')
        return cls(task,block,record['estimate'],graph,pins,wire,allowed,m,3+graph.q,len(wire),full,values)

    def cones(self):
        start=self.offset
        net=self.net
        topo=list(range(start,self.count))
        fanin={j:{k>>1 for k in r[1:] if k>>1>=start}
                 for j,r in enumerate(net.rows,start)}
        outs=set(v>>1 for v in net.outs)
        ancestors=[{j} for j in range(self.count)]
        for j in topo:
            for i in fanin[j]:ancestors[j]|=ancestors[i]
        for pair in combinations(topo,2):
            roots=set(pair)
            # A socket hidden entirely by the other one is a unary cut.
            kept=set(outs)
            for j in reversed(topo):
                if j in kept and j not in roots:kept.update(fanin[j])
            if not roots<=kept:continue
            paid=(set(topo)&kept)-roots
            candidates=tuple(j for j in topo if j in paid and not roots&ancestors[j])
            freed=tuple(j for j in topo if j not in paid)
            price=sum(FEES[net.rows[i-start][0]] for i in freed)
            yield pair,freed,candidates,price

    def test(self,pair,trial):
        return propagate(self.net,self.values[:self.offset],self.full,dict(zip(pair,trial,strict=True)))

    def make(self,pair,freed,divisors,price,strict=False):
        real=[self.values[i] for i in pair]
        def check(i):
            val=[self.full if i>>j&1 else 0 for j in range(2)]
            return ((real[0]^val[0])|(real[1]^val[1]))^self.full
        exact=tuple(check(i) for i in range(4))
        if strict:allowed=exact
        else:
            allowed=tuple(match(self.masks,self.test(pair,[self.full*(i>>j&1) for j in range(2)]),
                                self.full) for i in range(4))
        require(all((v&t)==t for v,t in zip(allowed,exact,strict=True)),'legal seed lost')
        val=tuple(sum(((v>>j)&1)<<i for i,v in enumerate(allowed)) for j in range(4<<self.m))
        return Cut(self,pair,freed,divisors,price,allowed,val)

    def bind(self,pair,columns):
        m=self.m
        cols=propagate(self.net,encode(m,self.net,self.pins),basis(m)[0],
                       dict(zip(pair,columns,strict=True)),True)
        b=self.block
        return inspect(self.task.rel,b.encoding,b.decoder,cols,b.witness)


def compress(v):
    return tuple(sorted(set(v)))


def classes(allowed,support):
    # Give each instruction a partial relation on the retained divisors.
    # Intersection on collision preserves every obligation. The decoder
    # may exploit differences already visible on the retained wires.
    rows=[]
    for j in range(0,len(allowed),4):
        demands={}
        for i in range(j,j+4):
            if allowed[i]==15:continue
            k=pack((x>>i)&1 for x in support)
            demands[k]=demands.get(k,15)&allowed[i]
            require(demands[k],'primary inputs missing')
        rows.append(demands)
    return rows


def intersect(x,y):
    z=x.copy()
    for k,v in y.items():
        z[k]=z.get(k,15)&v
        if z[k]==0:return None
    return z


def partition(rows,reverse=False):
    # Nonempty pairwise intersections are insufficient for three or
    # more labels. Maintain the exact intersection of the entire group.
    result=[None]*len(rows)
    groups=[]
    idx=sorted(range(len(rows)),key=lambda i:(sum(x.bit_count()-4 for x in rows[i].values()),
                                            -i if reverse else i))
    for j in idx:
        r=rows[j]
        proposals=[]
        for k,x in enumerate(groups):
            z=intersect(x,r)
            if z is not None:
                burden=sum(x.get(s,15).bit_count()-v.bit_count() for s,v in z.items())
                proposals.append((burden,k,z))
        if proposals:
            _,k,z=min(proposals)
            groups[k]=z
        else:
            k=len(groups)
            groups.append(r)
        result[j]=k
    return tuple(result),len(groups)



@dataclass
class Request:
    cut:object
    args:tuple
    task:tuple
    scheme:str
    alphabet:int
    cost:int

    @property
    def id(self):return sha(raw(self.task))

    def finish(self,solution):
        parent=self.cut.cell
        cols=material(self.args,solution,parent.m)
        # Recheck the uncompressed truth rows and the independently
        # interpreted whole machine, including terminal flags.
        vals=tuple(table(v,parent.m) for v in cols)
        actual=parent.test(self.cut.pair,vals)
        require(match(parent.masks,actual,parent.full)==parent.full,'substitution')
        return parent.bind(self.cut.pair,cols)


@dataclass
class Cut:
    cell:Cell
    pair:tuple
    freed:tuple
    divisors:tuple
    price:int
    allowed:tuple
    rows:tuple

    def budget(self):return self.price/3

    def pool(self,selected,scalars):
        c=self.cell
        used={0,c.full}
        for x in [c.wires[j] for j in (1,2,*selected)]+[scalar(t) for t in scalars]:
            v=table(x,c.m)
            if v in used:continue
            used.update((v,v^c.full))
            yield x,v

    def ask(self,scheme,limit=8):
        c=self.cell
        m=c.m
        count=1
        selected=self.divisors
        if scheme=='existing':scalars=c.pins
        elif scheme=='opcode':scalars=basis(m)[1]
        else:
            if scheme=='pure':selected=()
            if scheme=='cheap':selected=selected[-1:]
            pin_values=[c.values[i] for i in (1,2,*selected)]
            labels,count=partition(classes(self.rows,pin_values),scheme=='reverse')
            if scheme=='hot' and count<=limit-2:
                scalars=[pack(x==j for x in labels) for j in range(count)]
            else:
                scalars=[pack(x>>k&1 for x in labels) for k in range((count-1).bit_length())]
        pool=list(self.pool(selected,scalars))
        ans=reduce_problem(self.rows,pool,limit)
        if ans:
            args,task=ans
            extra=sum(x[0]=='s' and x[1] not in c.pins for x in args)
            return Request(self,args,task,scheme,count,extra)


def candidates(c,strict=False,limit=8,styles=('compact','existing','cheap','pure','hot')):
    for pair,freed,hidden,cost in c.cones():
        cut=c.make(pair,freed,hidden,cost,strict)
        used=set()
        for strategy in styles:
            x=cut.ask(strategy,limit)
            if x is None or x.id in used:continue
            used.add(x.id)
            yield x


def schedule(r):
    # Rank as a classical baseline before looking at any answers.
    c=r.cut
    bits=r.task[2].bit_length()
    choices=sum(v.bit_count() for v in r.task[1])
    slack=choices/bits
    return c.price-3*len(r.args)-1.5*r.cost+3*slack-.1*bits


def context(row,brain,lib,seed,budget):
    values=restore(row)
    ctx=Extended.make(values,row['width'],lib)
    actions=ctx.proposed(brain,seed,budget)
    starts,records=ctx.finish(actions)
    return values,ctx,starts,records


def initial(row,brain,lib,seed,budget,cap):
    values,ctx,starts,records=context(row,brain,lib,seed,budget)
    return [Cell.from_design(ctx,b,r) for b,r in starts[:cap]]


def shell(label):
    p=argparse.ArgumentParser(description=label)
    p.add_argument('book',type=Path)
    p.add_argument('--model',type=Path,default=STUDIES/'whole/results/weights/readout.safetensors')
    p.add_argument('--fixed',action='store_true')
    for k,v in dict(start=0,end=6,step=1,cap=1,budget=6,seed=3159,inputs=8).items():
        p.add_argument('--'+k,type=int,default=v)
    return p


def runner(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    return read(a.book),('common' if a.fixed else Generator(a.model)),lib


def test(a):
    t=cpu()
    book,brain,lib=runner(a)
    stats=Counter()
    for i in range(a.start,a.end,a.step):
        row=book['parts']['train'][i]
        cells=initial(row,brain,lib,a.seed,a.budget,a.cap)
        for c in cells:
            stats['cells']+=1
            stats['gates']+=len(c.net.rows)
            for ids,freed,divisors,price in c.cones():
                cut=c.make(ids,freed,divisors,price)
                stats['cuts']+=1
                stats['price']+=price
                stats['free']+=sum(t.bit_count()>1 for t in cut.rows)
                stats['truth']+=len(cut.rows)
                if a.full:
                    new=c.bind(ids,tuple(c.wires[j] for j in ids))
                    require(all(table(x,c.m)==table(y,c.m) for x,y in zip(new.cols,c.block.cols,strict=True)),
                            'round trip changed a wire')
            records=list(candidates(c,limit=a.inputs))
            if records:
                stats['distinct']+=len({t.id for t in records})
                stats['queries']+=len(records)
                stats['saved']+=sum(1 for t in records if t.scheme=='compact' and t.cost>0)
                best=max(records,key=schedule)
                stats['largest']+=best.cut.price
        if (i-a.start)%5==0:print(i,dict(stats),round(cpu()-t,3),flush=True)
    print('tested',dict(stats),round(cpu()-t,3))


if __name__=='__main__':
    p=shell(__doc__)
    p.add_argument('--full',action='store_true')
    test(p.parse_args())
