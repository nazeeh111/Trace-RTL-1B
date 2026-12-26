"""Lift an observed relation to a smaller independent set of live wires.

The projected domain is the intersection of permitted output tuples
across the entire fiber. An incompatible fiber returns a concrete
counterexample consisting of at most four original assignments. The
certificate is checked separately before it is used as supervision.
"""
from lifetime import axes,Problem,check,Solution,step,sha,np,actions
from pathlib import Path


def code():return sha(Path(__file__).read_bytes())


def indices(p,columns):
    n=len(columns)
    check(1<=n<=12 and p.mask.bit_length()<=256 and all(not q&~p.mask for q in columns),'projection dimensions')
    per=(p.mask.bit_length()+7)//8
    raw=b''.join(q.to_bytes(per,'little') for q in (*columns,*p.allowed))
    bits=np.unpackbits(np.frombuffer(raw,np.uint8).reshape(n+4,per),axis=1,bitorder='little')
    key=(1<<np.arange(n,dtype=np.int32))@bits[:n]
    codes=np.array([1,2,4,8],np.uint8)@bits[n:]
    return key,codes


def refutation(p,columns,rows):
    check(1<=len(rows)<=4 and len(rows)==len(set(rows)),'counterexample cardinality')
    prefix=None
    domains=15
    for i in rows:
        check(0<=i<p.mask.bit_length() and p.mask>>i&1,'row not in domain')
        value=tuple((col>>i)&1 for col in columns)
        if prefix is None:prefix=value
        check(value==prefix,'distinguishable rows')
        domains&=sum(((col>>i)&1)<<j for j,col in enumerate(p.allowed))
    check(not domains,'compatible counterexample')
    return tuple(rows)


def encode(rows,n):
    bits=np.bitwise_and(rows[None,:]>>np.arange(4,dtype=np.uint8)[:,None],1)
    fields=tuple(int.from_bytes(v.tobytes(),'little') for v in np.packbits(bits,axis=1,bitorder='little'))
    mask,x=axes(n)
    return Problem(x,fields,mask)


def contract(p,columns,certificate=True):
    n=len(columns)
    key,codes=indices(p,columns)
    rows=np.full(1<<n,15,np.uint8)
    np.bitwise_and.at(rows,key,np.where(codes,codes,np.uint8(15)))
    if not rows.all():
        if not certificate:return None,None
        bad=key==int(np.argmin(rows))
        witness=[]
        for output in range(4):
            hit=np.flatnonzero(bad&(codes>0)&((codes&(1<<output))==0))
            check(len(hit)>0,'missing contradiction')
            i=int(hit[0])
            if i not in witness:witness.append(i)
        return None,refutation(p,columns,witness)
    return encode(rows,n),None


def trace(p,w):
    """Suffixes in the same live coordinates as the recurrent writer."""
    n=len(p.inputs)
    w.verify(p)
    check(w==w.prune(n),'dead program')
    live=list(p.inputs)
    for t,(i,j,k) in enumerate(w.gates):
        limit=n+t
        needed={u>>1 for u in w.roots if u>=0}
        for a,b,c in w.gates[t:]:needed.update((a,b))
        chosen=sorted(x for x in needed if x<limit)
        if 2<=len(chosen)<=8:
            projected,counter=contract(p,tuple(live[u] for u in chosen))
            check(projected and counter is None,'invalid original')
            mapping={a:v for v,a in enumerate(chosen)}
            mapping.update({s:len(chosen)+s-limit for s in range(limit,n+len(w.gates))})
            suffix=Solution(tuple((mapping[a],mapping[b],c) for a,b,c in w.gates[t:]),
                        tuple(2*mapping[s//2]+(s&1) if s>=0 else s for s in w.roots)).verify(projected)
            check(suffix.prune(len(chosen))==suffix,'unused gate')
            yield t,projected,suffix
        live.append(step(i,j,k,live,p.mask))


def test():
    from twins import example
    from lifetime import solve
    import random
    rng=random.Random(189)
    nprojections=bad=steps=0
    # This conflict needs three rows. Testing all pairs cannot prove it.
    m,x=axes(2)
    p=Problem(x,(3,5,6,8),m)
    q,w=contract(p,(8,))
    check(q is None and len(w)==3,'missed triple')
    for n in range(2,9):
        cases=[example(n,2+i%5,913+i,i%2==0) for i in range(16)]
        _,_,_,witnesses,*_=solve(cases,5,150000)
        for p,ans in zip(cases,witnesses,strict=True):
            for turn in range(5):
                cols=tuple(rng.sample(p.inputs,rng.randrange(1,n+1)))
                q,cert=contract(p,cols)
                expected=[15]*(1<<len(cols))
                for i in range(p.mask.bit_length()):
                    j=sum(((a>>i)&1)<<h for h,a in enumerate(cols))
                    expected[j]&=sum(((a>>i)&1)<<h for h,a in enumerate(p.allowed))
                if q is None:
                    check(0 in expected and cert,'false contradiction')
                    bad+=1
                else:
                    actual=[sum(((a>>i)&1)<<h for h,a in enumerate(q.allowed)) for i in range(len(expected))]
                    check(expected==actual and cert is None,'domain mismatch')
                nprojections+=1
            if ans is not None:
                steps+=len(list(trace(p,ans)))
    check(0<bad<nprojections and steps>40,'test coverage')
    print(nprojections,bad,steps)


if __name__=='__main__':test()
