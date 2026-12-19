"""Typed, continuous TinyLlama input tokens for directed circuit neighborhoods."""
from collections import Counter,defaultdict
import numpy as np
import math
# One BOS, operators, port types, topology classes and two readout tokens.
IDS=[1,669,891,6228,3695,1577,8014,297,714,13524,2224,10809,2159,2920,1880,4482,4038,9055,1919,3883]
TYPES=['$_AND_','$_OR_','$_XOR_','$_NOT_','$_MUX_']
NAMES=['&','|','^','~','?','wire']
YOUNG=6
def typed(pre):
    ins,outs,rows=pre
    db={r[-1]:(TYPES.index(r[0]),tuple(r[1:-1])) for r in rows}
    fan=Counter(x for _,xs in db.values() for x in xs)
    fan.update(outs)
    depth={i:0 for i in ins+['0','1']}
    op={i:5 for i in depth}
    order=[]
    def visit(i):
        if i in depth:return depth[i]
        o,xs=db[i]
        v=1+max(visit(x) for x in xs)
        depth[i]=v;op[i]=o
        order.append(i)
        return v
    for i in outs:visit(i)
    if not order:raise ValueError('empty')
    height=defaultdict(int)
    for i in reversed(order):
        for a in db[i][1]:height[a]=max(height[a],height[i]+1)
    top=max(depth.values())
    return db,order,op,fan,depth,height,top

def describe(pre):
    db,order,op,fan,depth,height,top=typed(pre)
    count=len(order)
    # Each depth slice is a distribution over primitive operators, users, and children.
    a=np.zeros((4,6));b=np.zeros((4,6));pairs=np.zeros((6,6))
    bins=np.zeros((3,6));load=np.zeros(6)
    peak=0;critical=0
    for i in order:
        kind,xs=db[i]
        j=min(3,(depth[i]-1)*4//top)
        a[j,kind]+=1
        for x in xs:
            b[j,op[x]]+=1;pairs[kind,op[x]]+=1
        bins[min(2,fan[i]-1),kind]+=1
        load[kind]+=fan[i]
        critical+=depth[i]+height[i]==top
        peak=max(peak,fan[i])
    counts=a.sum(0)
    live_inputs=[x for x in pre[0] if fan[x]]
    pos=len(set(pre[1])&set(order))
    active=len(live_inputs)
    total=counts.sum()
    charges=np.array([.75,.75,1.55,.25,1.81,0.])
    base=max(.4,charges@counts)
    features=[math.log(total),math.log(base),math.log1p(active),math.log1p(pos),math.log(top),
              math.log1p(peak),math.log1p(max((fan[x] for x in live_inputs),default=0)),critical/total,
              active/total,pos/total,top/total]
    for z in [a,b,pairs,bins,counts,load]:features.extend(z.flatten()/total)
    vec=np.array(features,np.float32)
    # Soft tokens retain continuous ratios where a text decimal would consume several tokens.
    sig=np.zeros((16,len(IDS)),np.float32)
    sig[0,0]=1
    sig[1,19]=1
    def mixture(row,index,v):
        u=np.clip(v,0,1)
        sig[row,index]=.65
        sig[row,14]=u
        sig[row,15]=1-u
    mixture(2,12,math.log2(count+1)/12)
    mixture(3,11,math.log2(top+1)/7)
    for j in range(4):
        for k,z in enumerate([a,b]):
            t=4+2*j+k
            sig[t,1:7]=z[j]/max(z[j].sum(),1)
            sig[t,10 if k==0 else 6]+=.2
            sig[t,14]=z[j].sum()/total
    sig[12,1:7]=bins[1:].sum(0)/max(1,bins[1:].sum())
    sig[12,9]=.3+math.log1p(peak)/6
    sig[13,7]=min(1.,active/total)
    sig[13,8]=min(1.,pos/total)
    sig[13,13]=.4
    sig[13,10]=critical/total
    sig[14,16]=1
    sig[15,17]=1
    sig/=np.maximum(np.linalg.norm(sig,axis=1,keepdims=True),.1)
    return sig,vec,np.array([base,top],np.float32)
