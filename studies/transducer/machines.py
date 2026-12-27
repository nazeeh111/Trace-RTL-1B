"""Generate finite combinational scans with hidden, varying internal structure.

All train/selection/transfer families are assigned in advance. Construct
one parent relation per seed without any code variants; reduce equivalent
prefixes and canonicalize the residual order before deduplication. No
processor files or external IP enter these generators.
"""
from coordinates import (Stage,Chain,Graph,Universe,digest,extract,sha,raw,Path,require,
                         Counter,math,itertools,random,code as implementation)
import argparse,time,json,gzip
from collections import defaultdict

FAMILIES=dict(train=('walk','track','assign','clamp','shift','pattern','reset','scramble','mux','probe'),
              selection=('pair','race','modulo'),
              transfer=('choice','relation','status'))


def code():return sha(Path(__file__).read_bytes()+implementation().encode())


def specification(family,index):
    r=random.Random('states-1/%s/%d'%(family,index))
    fixed=family in FAMILIES['transfer']
    length=(6,10,16,24,32)[index%5] if fixed else r.randint(5,12)
    width=r.choice([3,4,4,5,6,7,8,8])
    n=r.choice([1,2,2,2])
    if family in ('pair','track','shift','scramble','assign','mux','choice','status'):
        width=r.choice([4,8])
    if family in ('track','pair','choice','status','race','relation','mux'):n=2
    if family=='race':width=7
    if family=='relation':width=6
    if family=='choice':width=8
    if family=='pair':width=8
    if family=='status':width=4
    alpha=1<<n
    # A stage is a total combinational function of a code and fresh raw
    # pins. Its true numeric labels will be removed by minimization.
    mask=width-1
    boundary=r.randint(1,mask)
    period=r.randint(2,5)
    symbol=list(range(alpha))
    r.shuffle(symbol)
    pattern=[r.randrange(alpha) for _ in range(mask)]
    maps=[]
    for a in range(alpha):
        perm=r.sample(range(width),width)
        maps.append((r.randrange(width),r.randrange(width),r.choice([-2,-1,1,2]),perm))
    flags=[r.randrange(1,(1<<width)-1) for _ in range(2)]
    start=r.randrange(width)
    def advance(q,a,k):
        b,c,d,permutation=maps[a]
        if family=='walk':return (q+d)%width
        if family=='track':
            # Two coupled status fields with independent set/clear events.
            top=(q>>1)^(a>>1)
            return ((top<<1)|((a&1) if q&2 else q&1))&mask
        if family=='assign':return ((q&b)^c)&mask
        if family=='clamp':return min(mask,max(0,q+d))
        if family=='shift':return ((q<<1)|((a^((q&b).bit_count() if a&1 else 0))&1))&mask
        if family=='pattern':
            prefix=pattern[:q]+[a]
            return max([0]+[i for i in range(1,width) if prefix[-i:]==pattern[:i]])
        if family=='reset':return min(mask,q+1) if a==0 else (b if q>=boundary else 0)
        if family=='scramble':return ((q^c) if q&b else (q^b))&mask
        if family=='mux':return ((q&b)|(c&~b)) if a&2 else q^(1<<(a&1))
        if family=='probe':return permutation[q] if a else q
        if family=='pair':return (((q>>1)+int(a==3))%4<<1)|(q&1 if a&1 else a>>1)
        if family=='race':return 0 if q==6 else min(6,q+(1 if (q&1)==(a&1) else 2)+(a==3))
        if family=='modulo':return (q*alpha+a)%width
        if family=='choice':return q if a==0 else ((a-1+(k%3)*3)%7+1)
        if family=='relation':
            eq=a in (0,3)
            comp=(q%3 if eq else 1+int(a==2))
            return comp+3*int((q>=3)^(a==3))
        if family=='status':
            return (q&1 if a==1 else int(a==3))|(2*int(q>=2 or a==0))
        raise ValueError('family')
    stages=[]
    for k in range(length):
        symbols=symbol[:]
        if not fixed and r.random()<.26:r.shuffle(symbols)
        table=tuple(advance(q,a,k) for q in range(width) for a in symbols)
        targets=[]
        if k+1==length:
            if fixed or r.random()<.65:
                targets.extend(tuple((v>>i)&1 for v in table) for i in range(mask.bit_length()))
            else:targets.extend(tuple((m>>v)&1 for v in table) for m in flags)
        elif (k+1)%period==0:
            m=flags[k%2]
            targets.append(tuple((m>>v)&1 for v in table))
        stages.append((n,table,tuple(targets)))
    return width,start,stages


def raw_chain(width,initial,stages):
    """Prune unreachable prefixes, then merge states with identical suffixes."""
    at=[{initial}]
    for n,t,y in stages:
        at.append({t[(q<<n)+v] for q in at[-1] for v in range(1<<n)})
    right={key:0 for key in at[-1]}
    maps=[right]
    for j in range(len(stages)-1,-1,-1):
        n,t,values=stages[j]
        classes={}
        left={}
        for q in sorted(at[j]):
            ids=range(q<<n,(q+1)<<n)
            observable=tuple((right[t[i]],*(int(x[i]) for x in values)) for i in ids)
            left[q]=classes.setdefault(observable,len(classes))
        right=left
        maps.append(left)
    maps.reverse()
    left=[initial]
    chain=[]
    x=0
    out=0
    for k,(n,t,values) in enumerate(stages):
        dest={}
        nxt=[]
        children=[]
        columns=[0]*len(values)
        for q in left:
            for j in range(q<<n,(q+1)<<n):
                z=maps[k+1][t[j]]
                if z not in dest:
                    dest[z]=len(nxt)
                    nxt.append(t[j])
                for i,column in enumerate(values):columns[i]|=int(column[j])<<len(children)
                children.append(dest[z])
        pins=tuple(range(x+1,x+n+1))
        ports=tuple(range(out,out+len(values)))
        chain.append(Stage(pins,len(left),len(nxt),tuple(children),ports,tuple(columns)).validate())
        left=nxt
        x+=n
        out+=len(values)
    return Chain(x,out,tuple(chain)).validate()


def direct(params,value):
    width,state,stages=params
    y=b=0
    for n,t,v in stages:
        i=(state<<n)+(value&((1<<n)-1))
        state=t[i]
        for q in v:
            y|=int(q[i])<<b
            b+=1
        value>>=n
    return y


def truth_digest(chain):
    # Canonical ROBDD across all pins, ignoring symbol boundaries,
    # unused inputs, output phases, constant, repeated and reordered roots.
    u=Universe(chain.order)
    roots=[]
    # Build the diagram backward from each emitted predicate. A forward
    # expansion through unreachable code assignments can grow far beyond
    # the number of distinct observable suffixes.
    frontier=[]
    for t in reversed(chain.stages):
        equations=[tuple((mask>>i)&1 for i in range(t.rows)) for mask in t.values]
        equations.extend(tuple(labels[v] for v in t.destinations) for labels in frontier)
        frontier=[]
        for targets in equations:
            wires=list(targets)
            for pin in reversed(t.inputs):
                step=1<<(pin-t.inputs[0])
                wires=[u.node(pin-1,wires[j],wires[j+step])
                       for i in range(0,len(wires),2*step) for j in range(i,i+step)]
            require(len(wires)==t.count,'state discharge')
            frontier.append(wires)
    roots=[q[0] for q in frontier]
    roots={v&~1 for v in roots if v>1}
    active=0
    for q in roots:active|=u.dep[q>>1]
    positions={j:i for i,j in enumerate(j for j in range(u.n) if active>>j&1)}
    memo={0:'0',1:'1'}
    def stamp(v):
        if v in memo:return memo[v]
        rank,p,q=u.split(v)
        memo[v]=sha(raw([positions[rank],stamp(p),stamp(q)]))
        return memo[v]
    return sha(raw(sorted(stamp(z) for z in roots))),len(positions)


def build(train,selection,transfer):
    sizes=dict(train=train,selection=selection,transfer=transfer)
    stats=Counter()
    seen=set()
    rows={}
    for part in reversed(FAMILIES):
        rows[part]=[]
        for i in range(sizes[part]):
            for family in FAMILIES[part]:
                x=specification(family,i)
                t=raw_chain(*x)
                key,n=truth_digest(t)
                if n<4 or t.width<3:
                    stats[part+'_simple']+=1
                    continue
                if key in seen:
                    stats[part+'_duplicate']+=1
                    continue
                seen.add(key)
                rows[part].append(dict(family=family,index=i,digest=key,active=n,
                        width=t.width,inputs=t.pins,outputs=t.outputs,signature=digest(t)))
                stats.update({family:1})
        print(part,len(rows[part]),flush=True)
    return dict(families=FAMILIES,version=code(),sizes=sizes,parts=rows,stats=stats)


def reconstruct(row):
    t=raw_chain(*specification(row['family'],row['index']))
    require(digest(t)==row['signature'],'program change')
    return t


def load(path):
    book=json.loads(gzip.decompress(path.read_bytes()))
    require(book['version']==code() and raw(book['families'])==raw(FAMILIES),'manifest')
    keys=set()
    for part,rows in book['parts'].items():
        for row in rows:
            require(row['family'] in FAMILIES[part] and row['digest'] not in keys,'overlap')
            keys.add(row['digest'])
    return book


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--train',type=int,default=448)
    p.add_argument('--selection',type=int,default=96)
    p.add_argument('--transfer',type=int,default=40)
    a=p.parse_args()
    tic=time.process_time()
    data=build(a.train,a.selection,a.transfer)
    a.out.write_bytes(gzip.compress(raw(data),mtime=0))
    book=load(a.out)
    print('manifest',sha(raw(data)),book['stats'],time.process_time()-tic)

