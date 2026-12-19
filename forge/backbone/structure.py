"""Causal pre-map graph features and training-only supervision from mapped implementations."""
from collections import Counter,defaultdict
import numpy as np,math,random
from circuit import typed,TYPES,describe
from pathlib import Path
import torch

def probabilities(op,values):
    a=values[0]
    if op==0:return a&values[1]
    if op==1:return a|values[1]
    if op==2:return a^values[1]
    if op==3:return ~a
    if op==4:return (a&~values[2])|(values[1]&values[2])
    raise ValueError('gate')

def nodes(pre):
    """No synthesis, post-map labels or PPA engine are consulted here."""
    db,order,op,fan,depth,height,top=typed(pre)
    ins,outs,_=pre
    mask=(1<<128)-1
    rng=random.Random(129)
    bits={i:rng.getrandbits(128) for i in ins}
    bits['0']=0;bits['1']=mask
    cone={i:1<<j for j,i in enumerate(ins)}
    cone['0']=cone['1']=0
    goals=set(outs)
    index={v:j for j,v in enumerate(order)}
    features=np.zeros((len(order),36),np.float32)
    labels=np.zeros((len(order),5),np.int32)
    labels[:,:3]=-1
    edges=[]
    for k,i in enumerate(order):
        kind,xs=db[i]
        h=features[k]
        z=bits[i]=probabilities(kind,[bits[x] for x in xs])&mask
        h[kind]=1
        support=0;overlap=0
        for j,x in enumerate(xs):
            h[5+op[x]]+=1.
            shared=support&cone[x]
            overlap+=shared.bit_count()
            support|=cone[x]
            if x in index:
                q=index[x]
                features[q,11+kind]+=1/max(1,fan[x])
                labels[k,j]=q
                edges.append((q,k))
        cone[i]=support
        p=z.bit_count()/128
        t=support.bit_count()
        h[16:]=[int(i in goals),int(fan[i]>1),math.log1p(fan[i])*.3,
                math.log1p(max(fan[x] for x in xs))*.3,math.log1p(t)*.3,overlap/max(1,t),
                p,4*p*(1-p),depth[i]/top,height[i]/top,int(height[i]+depth[i]==top),
                (height[i]+depth[i])/top,math.log1p(depth[i])*.3,math.log1p(height[i])*.3,
                (max(depth[x] for x in xs)-min(depth[x] for x in xs))/top,
                int(len(set(xs))<len(xs)),sum(fan[x]==1 for x in xs)/len(xs),
                int('0' in xs or '1' in xs),min(1.,math.log1p(len(order))/8),math.log1p(top)*.25]
        labels[k,3]=fan[i]
        labels[k,4]=kind
    return features,labels,np.asarray(edges,np.int32).reshape(-1,2)

def family(name):
    n=name.split('_')[0]
    if n in ('MUX2','MUX4'):return 0
    if n.startswith(('XOR','XNOR')):return 1
    if n.startswith(('INV','BUF')):return 2
    if n.startswith(('AOI','OAI')):return 3 if n in ('AOI21','OAI21') else 4
    if n.endswith('2'):return 5
    if n.endswith('3'):return 6
    return 7

def gather(allnodes,ids):
    x=[];rows=[];edges=[];sizes=[];offset=1
    for i in ids:
        a,b,c=allnodes[i]
        if len(a)==0:raise ValueError('empty graph')
        sizes.append(len(a))
        x.append(a)
        row=b.copy()
        row[:,:3]=np.where(b[:,:3]>=0,b[:,:3]+offset,0)
        rows.append(row)
        edges.append(c+offset)
        offset+=len(a)
    batch=np.repeat(np.arange(len(ids)),sizes)
    return (torch.from_numpy(np.concatenate(x)),torch.from_numpy(np.concatenate(rows).astype(np.int64)),
            torch.from_numpy(np.concatenate(edges).T.astype(np.int64)),torch.from_numpy(batch),
            torch.as_tensor(sizes,dtype=torch.float32))
def supervised(post,area):
    # Eight physically measured cell-area components, used only as auxiliary targets.
    v=np.zeros(8,np.float32)
    for cell in post[2]:v[family(cell[0])]+=area[cell[0]]
    return v

def skeleton(graph):
    """Lower the agent's AIG to the primitive vocabulary seen before ABC.

    This is an inference-only approximation. The implementation check always
    uses the complete reproducible Yosys flow on the generated Verilog.
    """
    ids=['0']+list(range(2,graph.n+2))
    inputs=ids[1:]
    rows=[];memo={0:'0',1:'1',**{2*i:b for i,b in enumerate(ids) if i}}
    def add(tag,xs):
        z=graph.n+2+len(rows)
        rows.append([TYPES[tag],*xs,z])
        return z
    def value(v):
        if v in memo:return memo[v]
        a,b=graph.gates[v>>1]
        # Recover a Shannon mux or a parity node, using the same cofactor
        # test as the Boolean-to-RTL emitter.
        out=None
        if a&b&1 and min(a,b)>>1>graph.n:
            left,right=graph.gates[a>>1],graph.gates[b>>1]
            for j,x in enumerate(left):
                for k,y in enumerate(right):
                    if x!=y^1:continue
                    u,w=left[1-j],right[1-k]
                    if u==w^1:
                        out=add(2,[value(x&~1),value(u&~1)])
                        if (x^u^v)&1:out=add(3,[out])
                    else:
                        out=add(4,[value(w^1^(v&1)),value(u^1^(v&1)),value(x)])
                    break
                if out is not None:break
        if out is None:
            phase=v&1
            out=add(int(phase),[value(a^phase),value(b^phase)])
        memo[v]=out
        return out
    return [inputs,[value(v) for v in graph.out],rows]
