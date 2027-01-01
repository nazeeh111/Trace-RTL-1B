"""Exact binary check of a synthetic movement ALU by operation cofactors.

All opcodes and every data and count input are covered. The reference
evolves from the opcode rule, independently of the construction grammar.
This check is for synthetic supervision. Processor submissions keep their
own whole-module proof, followed by independent implementation checks.
"""
from pathlib import Path
from dual_word import require,sha
from splice_bus import Universe,shift,lut,code as earlier


def code():return sha(Path(__file__).read_bytes()+earlier().encode())


def swap(u,control,values):
    for bit in reversed(control):
        n=len(values)//2
        values=[tuple(u.MUX(bit,x,y) for x,y in zip(a,b,strict=True))
            for a,b in zip(values[:n],values[n:],strict=True)]
    require(len(values)==1,'selector coverage')
    return values[0]


def targets(d):
    w=d.w
    require(not any(d.narrow),'narrow words need a separate reference')
    order=tuple(v for i in range(1,w+1) for v in (i,w+i))
    u=Universe(order,cap=200000)
    a,b=tuple(u.pins[1:w+1]),tuple(u.pins[w+1:])
    result=[]
    for f,m in zip(d.values,d.moves,strict=True):
        if m:
            require(m.source==0 and m.count==1,'unexpected shift operands')
            row=swap(u,b[:d.k],[shift(i,a,m.direction,m.method) for i in range(w)])
        else:
            c=f.origin
            v=[]
            for x,y in zip(a,b,strict=True):
                state=(x,y,c)
                v.append(lut(u,f.emit,state))
                c=lut(u,f.transition,state)
            if f.flag:v[0]=lut(u,f.end,state)
            row=tuple(v)
        result.append(row)
    return u,a,b,result


def cofactor(u,d,g,j,a,b):
    x,y,z=d.axes()
    require(len(g.out)==d.w and g.n==d.m+2*d.w and x==tuple(range(d.m+1,d.m+d.w+1))
            and y==tuple(range(d.m+d.w+1,g.n+1)) and z==tuple(range(1,d.m+1)),'ALU interface')
    # First constant-fold and prune the opcode cofactor. Expanding even
    # disconnected carry cones can be exponential when the movement
    # feeds one operand but no output consumes the resulting carry.
    start=1+2*d.w
    table=[0,*((j>>i)&1 for i in range(d.m)),*(2*q for q in range(1,start))]
    nodes=[None]*start
    for left,right in g.gates[g.n+1:]:
        l,r=table[left>>1]^(left&1),table[right>>1]^(right&1)
        if l==0 or r==0 or l==(r^1):v=0
        elif l==1 or l==r:v=r
        elif r==1:v=l
        else:
            v=2*len(nodes)
            nodes.append((l,r))
        table.append(v)
    outputs=tuple(table[bit>>1]^(bit&1) for bit in g.out)
    live=bytearray(len(nodes))
    for v in outputs:live[v>>1]=1
    for k in range(len(nodes)-1,start-1,-1):
        if live[k]:
            l,r=nodes[k]
            live[l>>1]=live[r>>1]=1
    data=[0,*a,*b]+[0]*(len(nodes)-start)
    apply=u.AND
    for k in range(start,len(nodes)):
        if live[k]:
            l,r=nodes[k]
            data[k]=apply(data[l>>1]^(l&1),data[r>>1]^(r&1))
    return tuple(data[bit>>1]^(bit&1) for bit in outputs)


def prove(site,graphs):
    d=site.d
    require(d and not site.rec and not site.taps,'synthetic shifts only')
    u,a,b,expected=targets(d)
    proof={}
    for h,g in graphs.items():
        require(sha(g.binary())==h and len(expected)==1<<d.m,'mismatch')
        if len(u.nodes)>50000:u,a,b,expected=targets(d)
        for j,v in enumerate(expected):
            require(cofactor(u,d,g,j,a,b)==v,'opcode mismatch')
        proof[h]=dict(method='op-bdd',modes=len(expected),nodes=len(u.nodes))
    return proof

