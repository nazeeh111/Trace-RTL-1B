"""Represent a live program and the exact effects of intervening on pairs.

All inputs come from the current operands, netlist and required relation.
No action count, teacher decision order, measured timing, boundary name,
program identity or price appears in the representation.
"""
from two_holes import (Path,Problem,Solution,replay,signal,step,valid_bits,check,openings,
                       ABSENT,AUX,unpack,hashlib,Counter)
import two_holes
import numpy as np
from dataclasses import dataclass

N=20
PAIRS=45
NODE=40
PAIR=36
FORMAL_NODE=34
FORMAL_PAIR=14
OPS=8
COLS=3


def code():return hashlib.sha256(Path(__file__).read_bytes()+two_holes.code().encode()).hexdigest()


def decode_expr(q):
    """Operation, result inversion, first and second operand. -1 means unused."""
    if q==ABSENT:return 0,-1,-1,-1
    if q in (-2,-1):return 1,q&1,-1,-1
    if q<2048:
        check(0<=q<=(2*AUX+1),'operand')
        return 2,q&1,q>>1,-1
    a,b,k,s=unpack(q)
    return 3+k,s,a,b


def encode_expr(row):
    k,s,a,b=map(int,row)
    if k==0:q=ABSENT
    elif k==1:q=s-2
    elif k==2:q=2*a+s
    else:q=2*((k-2)*1024+32*a+b)+s
    check(decode_expr(q)==(k,s,a,b),'illegal instruction')
    return q


def action(move):
    return [decode_expr(q) for q in move[:3]]


def fraction(q,n):return q.bit_count()/n


def observations(h):
    # Histogram of the complete four-bit legality mask, expressed in
    # flip coordinates relative to the original values. Marginal change
    # costs cannot reveal whether two individually bad changes cancel.
    p=h.relation
    m=p.mask
    n=m.bit_count()
    x,y=h.old
    r=[valid_bits(p.allowed,x^(m if i&1 else 0),y^(m if i&2 else 0)) for i in range(4)]
    check(r[0]==m,'baseline not permitted')
    u,v,w=r[1:]
    regions=[m]
    for b in (u,v,w):
        regions=[a&~b for a in regions]+[a&b for a in regions]
    check(sum(a.bit_count() for a in regions)==n,'partition')
    hist=[fraction(a,n) for a in regions]
    moments=[fraction(a,n) for a in (u,v,w,u&v,u&w,v&w,w&~(u|v))]
    turns=[fraction(a,n) for a in p.allowed]
    return hist+moments+turns+[h.freedom/(n*3),h.coupled/n,fraction(w^(u&v),n)]


@dataclass
class State:
    nodes:np.ndarray
    link:np.ndarray
    holes:np.ndarray
    pair:np.ndarray
    access:np.ndarray
    rows:list

    def data(self):
        return dict(nodes=self.nodes,link=self.link,holes=self.holes,pair=self.pair,access=self.access)


def describe(p,w,include_formal=True):
    """Typed bidirectional fanin graph and a joint pair table."""
    n=len(p.inputs)
    size=n+len(w.gates)
    m=p.mask
    r=m.bit_count()
    check(2<=n<=10 and 2<=len(w.gates)<=10 and 1<=m.bit_length()<=256,'program domain')
    out,x=replay(p,w,{})
    feats=np.zeros((N,NODE),np.float32)
    links=np.zeros((3,N,N),np.int8)
    pairs=np.zeros((PAIRS,PAIR),np.float32)
    holes=np.full((PAIRS,2),-1,np.int8)
    access=np.zeros((PAIRS,N+1),np.int8)
    depths=[0]*n
    users=[[] for _ in range(size)]
    ancestor=[1<<i for i in range(n)]
    inputs=[set() for _ in range(size)]
    for i,(a,b,k) in enumerate(w.gates,n):
        feats[i,4+k]=1.
        ancestor.append((1<<i)|ancestor[a]|ancestor[b])
        depths.append(1+max(depths[a],depths[b]))
        for j,q in enumerate((a,b)):
            kind=2 if k==4 else k>>j&1
            links[kind,i,q]=1
            inputs[i].add(q)
            users[q].append((i,kind))
    toward=[0]*size
    for i in reversed(range(size)):
        if users[i]:toward[i]=max(toward[j] for j,k in users[i])+1
    for i,t in enumerate(x):
        feats[i,:4]=[1.,i<n,i<2,i>=n]
        uses=Counter(k for j,k in users[i])
        root=[int(q==i*2+s) for q in w.roots for s in (0,1)]
        feats[i,9:18]=[depths[i]/10,toward[i]/10,*(uses[k]/4 for k in range(3)),*root]
        effect=[t,t^out[0],t^out[1],out[0]^out[1],t&out[0],t&out[1]]
        feats[i,18:24]=[fraction(a,r) for a in effect]
        feats[i,24:32]=[fraction(u&v,r) for u in p.allowed for v in (t,m^t)]
        feats[i,32:34]=[(ancestor[i]&((1<<n)-1)).bit_count()/n,len(users[i])/8]
        if i>=n and include_formal:
            (a,b),_=replay(p,w,{i:m^t})
            bad=m^valid_bits(p.allowed,a,b)
            feats[i,FORMAL_NODE:]=[fraction(z,r) for z in
                    (bad,bad&t,a^out[0],b^out[1],(a^out[0])&(b^out[1]),(a^out[0])|(b^out[1]))]
    rows=list(openings(p,w))
    for q,h in enumerate(rows):
        i,j=h.i,h.j
        a,b=h.old
        holes[q]=[i,j]
        access[q,list(h.labels)]=1
        access[q,AUX]=1
        common=len({k for k,_ in users[i]}&{k for k,_ in users[j]})
        pairs[q,:FORMAL_PAIR]=[1.,h.removed/10,len(h.labels)/20,bool(ancestor[j]>>i&1),
            len(inputs[i]&inputs[j])*.5,common/4,(ancestor[i]&ancestor[j]).bit_count()/20,
            abs(depths[i]-depths[j])/10,fraction(a^b,r),fraction(a&b,r),
            fraction(a&~b,r),fraction(b&~a,r),len(w.gates)/10,n/10]
        if include_formal:pairs[q,FORMAL_PAIR:]=observations(h)
    check(np.all(feats[size:]==0) and np.isfinite(pairs).all(),'state')
    return State(feats,links,holes,pairs,access,rows)

