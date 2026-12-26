"""Search and independently replay latent control assignments.

A program contains a list of codes, one per distinct input word selected
by the original controls. Codes need not cover the internal address space.
A controlled step can reroute every occurrence of a row simultaneously.
"""
from quotient import (Table,Word,Graph,paint,histogram,projected,geometric,truth,verify,
                      raw,sha,np,Path,check,revision,selector)
from factors import signature,expand
from routing import uniform,lru_cache
from tablegen import read,restore
from collect_bus import open_db,dump,fetch,cpu
import argparse
import random
import time
import math


def version():return sha(Path(__file__).read_bytes()+(revision()+signature()).encode())


class Domain:
    def __init__(self,t):
        self.t=t
        self.first,self.link=histogram(t.data)
        self.active=t.data[self.first]
        self.count=len(self.first)
        check(self.count>=2,'constant')
        self.k=(self.count-1).bit_length()
        self.size=1<<self.k
        self.keys=tuple(2*(i+1) for i in range(t.selectors))

    def assign(self,codes):
        # Empty addresses repeat a valid word with maximal shared suffix.
        u=np.asarray(codes,np.int32)
        check(len(u)==self.count and len(set(u.tolist()))==len(u) and min(u)>=0 and max(u)<self.size,'collision')
        order=np.full(self.size,-1,np.int32)
        order[u]=np.arange(self.count)
        holes=(order<0)
        ids=np.arange(self.size)
        for i in range(self.k-1,-1,-1):
            if not holes.any():break
            order[holes]=order[ids[holes]^(1<<i)]
            holes=(order<0)
        check(not holes.any(),'hole')
        data=self.active[order]
        assigned=u[self.link]
        terms=tuple(truth((assigned>>j)&1) for j in range(self.k))
        return Word(tuple(range(self.t.width)),tuple(range(self.t.selectors)),terms,data,'learned')

    def charge(self,w):
        decoder=Graph(self.t.selectors)
        cache={}
        decoder.out=[selector(decoder,self.keys,t,cache) for t in w.decode]
        size,depth=decoder.score()
        return 2.5*size,depth

    def build(self,codes,plan):
        w=self.assign(codes)
        g=Graph(self.t.inputs+self.t.selectors)
        g.out=paint(g,self.t,w,plan,{})
        return verify(self.t,g.prune())


@lru_cache(None)
def completions(n):
    seen=set()
    plans=[]
    for b in (1,2,3):
        for reverse in (False,True):
            p=uniform(n,b,reverse)
            if p in seen:continue
            seen.add(p)
            plans.append(p)
    return tuple(plans)


def finish(rows):
    n=len(rows).bit_length()-1
    def price(p):
        t=rows
        cost=0
        for a in p:
            node=expand(t,(a,))
            cost+=float(node.x[0,0])
            t=node.children[0]
        return cost
    return min((price(p),p) for p in completions(n))


def score(d,codes):
    word=d.assign(codes)
    overhead,depth=d.charge(word)
    cells,plan=finish(word.data)
    return overhead+cells,plan,overhead,depth


def predecessors(d):
    # A purely wire-based correlation. No shifts, instruction opcodes,
    # generator settings or wire numbers are assumed.
    x=d.active
    counts=np.maximum(1,(x>=2).sum(1))
    y=np.zeros((len(x),d.t.inputs),np.float32)
    a,b=np.where(x>=2)
    np.add.at(y,(a,(x[a,b]>>1)-1),1.)
    norm=np.linalg.norm(y,axis=1,keepdims=True)
    y/=np.maximum(norm,1.)
    coverage=y@y.T
    exact=(x[:,None,:]==x[None,:,:]).mean(2)
    return coverage+exact-.25*np.abs(counts[:,None]-counts[None,:])/max(counts)


def hypotheses(d):
    # Initial order, projections, output-aligned order and overlap walks.
    yield 'dense',range(d.count)
    yield 'projection',projected(d.first,d.t.selectors)
    yield 'spatial',geometric(d.active)
    conn=predecessors(d)
    for i in {0,int(np.argmin(np.sum(conn,1)))}:
        seq=[i]
        rest=set(range(d.count))-{i}
        while rest:
            tail=seq[-1]
            nxt=max(rest,key=lambda j:(conn[tail,j],-j))
            seq.append(nxt)
            rest.remove(nxt)
        yield 'overlap',np.argsort(seq)
    for index in range(d.t.selectors):
        address=d.first
        priority=(address&((1<<index)-1))|((address>>(index+1))<<index)
        high=(address>>index)&1
        # Fold the two halves around an arbitrary coordinate.
        for side in [False,True]:
            mask=(1<<(d.t.selectors-1))-1
            v=priority^(mask*(high^int(side)))
            order=np.argsort(v+high*(mask+1))
            yield 'fold',np.argsort(order)


def perturb(d,old,rng):
    out=list(old)
    a,b=sorted(rng.sample(range(d.count),2))
    tag=rng.randrange(8)
    if tag==0:
        out[a:b+1]=reversed(out[a:b+1])
    elif tag==1:
        i=rng.randrange(d.k)
        high=rng.randrange(1<<max(0,d.k-1))
        control=(high&((1<<i)-1))|((high>>i)<<(i+1))
        out=[v^(1<<i) if (v&control).bit_count()&1 else v for v in out]
    elif tag==2 and d.count<d.size:
        out[a]=rng.choice(sorted(set(range(d.size))-set(out)))
    elif tag==3:
        j=rng.randrange(d.k)
        mask=(1<<j)-1
        u,v=out[a]>>j,out[b]>>j
        out=[(w&mask)|((u^v^(w>>j))<<j) if w>>j in (u,v) else w for w in out]
    elif tag==4:
        v=out.pop(b)
        out.insert(a,v)
    elif tag==5:
        # Rewrite an entire subcube instead of one pair.
        bit=rng.randrange(d.k)
        mask=1<<bit
        cond=out[a]>>bit+1
        out=[v^mask if v>>bit+1==cond else v for v in out]
    else:out[a],out[b]=out[b],out[a]
    return tuple(out)


def explore(t,steps,seed):
    d=Domain(t)
    rng=random.Random(t.digest()+'-code-'+str(seed))
    options=[]
    seen={}
    def consider(codes,origin,parent=-1):
        c=tuple(map(int,codes))
        if c in seen:return seen[c]
        cost,plan,decode,depth=score(d,c)
        index=seen[c]=len(options)
        options.append(dict(codes=c,score=cost,decode=decode,depth=depth,
                            plan=plan,origin=origin,parent=parent))
        return index
    for label,codes in hypotheses(d):consider(codes,label)
    initial=len(options)
    def key(i):return options[i]['score'],i
    best=min(range(len(options)),key=key)
    start=best
    frontier=sorted(range(len(options)),key=key)[:4]
    for j in range(steps):
        if len(options)==math.factorial(d.size)//math.factorial(d.size-d.count):break
        p=rng.choice(frontier) if rng.random()<.65 else best
        i=consider(perturb(d,options[p]['codes'],rng),'mutate',p)
        if i in frontier:continue
        best=min(best,i,key=key)
        # Keep one non-elite child to explore beyond the greedy frontier.
        front=sorted(frontier+[i],key=key)
        frontier=front[:3]
        if len(front)>3:frontier.append(rng.choice(front[3:]))
    winning=options[best]
    g=d.build(winning['codes'],winning['plan'])
    plain=finish(t.data)
    walk=[best]
    while options[walk[-1]]['parent']>=0:walk.append(options[walk[-1]]['parent'])
    crossing=sum(options[i]['score']>options[j]['score'] for i,j in zip(walk,walk[1:]))
    return dict(default=plain,count=d.count,bits=d.k,initial=initial,anchor=start,best=best,
                graph=sha(g.binary()),size=g.score(),events=options,crossing=crossing,lineage=walk[::-1])


def config(book,steps,seed):
    return dict(version=version(),parents=sha(raw(book)),steps=steps,seed=seed)


def collect(a):
    book=read(a.book)
    db=open_db(a.db,config(book,a.steps,a.seed))
    begin=time.monotonic()
    start=cpu()
    count=events=improved=mutants=walks=0
    saved=0.
    check(0<a.lanes and 0<=a.lane<a.lanes and a.limit>0,'range')
    for j,r in enumerate(book['parts'][a.part][:a.limit]):
        if j%a.lanes!=a.lane or fetch(db,r):continue
        t=restore(r)
        then=cpu()
        result=explore(t,a.steps,a.seed)
        result.update(record=r,seconds=cpu()-then)
        with db:db.execute('insert into trials values (?,?,?,?)',(r['hash'],a.part,j,dump(result)))
        items=result['events']
        count+=1
        events+=len(items)
        cost=items[result['best']]['score']
        base=result['default'][0]
        improved+=cost<base
        mutants+=cost<min(base,items[result['anchor']]['score'])
        walks+=result['crossing']>0
        saved+=max(0,1-cost/max(1,base))
        if count<=6 or count%25==0:
            print(a.part,j,count,events,improved,mutants,walks,round(saved/count,5),
                  round(cpu()-start,3),round(time.monotonic()-begin,3),flush=True)
    print('finished',a.part,count,events,improved,mutants,walks,round(saved/max(1,count),5),
          round(cpu()-start,3),round(time.monotonic()-begin,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--part',choices=['train','selection'],default='train')
    for k,v in dict(limit=1<<20,steps=96,seed=217,lanes=1,lane=0).items():
        p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
