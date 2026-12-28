"""Exhaust all concretizations, not just those produced by the prior stage."""
from relational import (norm,full,legal,column,construct,solve,specification,matrix,require,
                       Stage,random,Counter,time,np,itertools,Chain,tuples,Graph,extract,
                       Universe,separates_pairs,remaining,code)
from machines import raw_chain,specification as example,direct,FAMILIES
from check_states import simulate


def split_code(m,rng):
    nodes=[(1<<m)-1]
    labels=[]
    while nodes:
        k=rng.randrange(len(nodes))
        states=nodes.pop(k)
        if states.bit_count()<2:continue
        a=0
        while not (a and states^a):a=states&rng.getrandbits(m)
        b=states^a
        nodes.extend((a,b))
        labels.append(norm(a,b))
    return tuple(sorted(labels))


def consistent(block,q,assignment):
    for j,(z,o) in enumerate(block):
        value=assignment>>j&1
        if (z if value else o)>>q&1:return False
    return True


def independent(t,u,v,level):
    shared=specification(t,[v])
    a,d,ops,roots=solve(t,u,shared,level,True)
    fields=roots[shared[2]].tolist()
    seen=0
    for q in range(t.count):
        for x in range(1<<len(u)):
            if not consistent(u,q,x):continue
            for k in range(t.alphabet):
                seen+=1
                values=[0]+[x>>j&1 for j in range(len(u))]+[k>>j&1 for j in range(t.n)]
                def read(i):return values[i>>1]^(i&1)
                for op,p,r,s in ops[len(values):].tolist():
                    require(1<=op<=3,'opcode')
                    i,j,z=read(p),read(r),read(s)
                    values.append((i&j,i^j,z if i else j)[op-1])
                outputs=[read(i) for i in fields]
                target,visible=t.advance(q,k)
                require(tuple(outputs[:len(visible)])==tuple(visible),'observable')
                out=sum(x<<j for j,x in enumerate(outputs[len(visible):]))
                require(consistent(v,target,out),'next cube')
    return int(a[0]),int(d[0]),seen


def check():
    rng=random.Random(224)
    start=time.process_time()
    counts=Counter()
    for i in range(48):
        m=rng.randrange(2,9)
        width=3 if i%4==0 else i%2+1
        n=rng.randint(1,min(8,m<<width))
        size=m<<width
        perm=list(range(n))+[rng.randrange(n) for _ in range(size-n)]
        rng.shuffle(perm)
        t=Stage(tuple(range(1,width+1)),m,n,tuple(perm),tuple(range(i%3)),
                 tuple(rng.getrandbits(size) for _ in range(i%3))).validate()
        left=(full(m),split_code(m,rng))
        right=(split_code(n,rng),full(n))
        level=i%4
        a,d=matrix(t,left,right,level)
        for j,u in enumerate(left):
            for k,v in enumerate(right):
                cost,delay,seen=independent(t,u,v,level)
                require(cost==a[j,k] and delay==d[j,k],'pool dependence')
                counts.update(programs=1,concrete=seen,extra=seen-t.rows)
        require(not legal(m,left[0][1:]),'overlapping words')
    for name in FAMILIES['train']:
        for j in range(6):
            args=example(name,j)
            c=raw_chain(*args)
            plan=[split_code(m,rng) for m in c.sizes]
            g,r=construct(c,plan,j%3)
            baseline=construct(c,[full(m) for m in c.sizes],j%3)[0]
            dd=Universe(c.order,cap=200000)
            require(dd.load(g)==dd.load(baseline),'all input assignments')
            for _ in range(32):
                word=rng.getrandbits(c.pins)
                require(direct(args,word)==simulate(g,word)==c.simulate(word),'circuit mismatch')
            counts.update(whole=1,freed=r['free'],sim=32)
    require(counts['extra']>0 and counts['freed']>0,'no free bits')
    print('PASS',dict(counts),'CPU',round(time.process_time()-start,4))


if __name__=='__main__':check()
