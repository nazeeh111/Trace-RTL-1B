"""Command semantics and physical path descriptors for constructive predictions."""
import numpy as np
from pathlib import Path
from collections import Counter
from potential_cost import feature,scale,controls,clean,SIZE,GLOBAL,AIG,code as cover
from dual_word import require,sha


def code():return sha(Path(__file__).read_bytes()+cover().encode())


def source(site):
    """Instruction multiset plus code proximity. No source or family identity."""
    k=site.w.bit_length()-1
    vals=site.values
    m=(len(vals)-1).bit_length()
    require(len(vals)==1<<m,'opcode count')
    moves=site.d.moves if site.d else (None,)*len(vals)
    kinds=[]
    bits=[]
    for v,t in zip(vals,moves,strict=True):
        if t:cat=22+int(t.direction)+int(t.method=='sign')
        elif v.flag:cat=21 if v.transition in (246,111) else 20
        elif v.transition:
            cat=16+int(bool(v.origin))+2*int(v.transition in (212,178))
        else:cat=v.emit&15
        kinds.append(cat)
        bits.append([int(t is not None),int(v.flag),int(v.origin),int(v.transition!=0),
            *((int(z)>>i)&1 for z in (v.emit,v.transition,v.end or 0) for i in range(8))])
    bits=np.asarray(bits,dtype=np.float64)
    cnt=np.bincount(kinds,minlength=25)
    z=[site.w,m,len(set(vals)),int(bool(site.d)),len(set(kinds)),
         np.mean(cnt[cnt>0]),np.std(cnt[cnt>0]),max(cnt)]
    z.extend(cnt/len(vals))
    z.extend(cnt>0)
    neighbors=np.arange(len(vals))
    flips=np.stack([(bits!=bits[neighbors^(1<<j)]).mean(0) for j in range(m)])
    z.extend(bits.mean(0))
    z.extend(flips.mean(0))
    z.extend(flips.max(0))
    z.append(float(np.mean([sum(v&1 for v in row) for row in bits.astype(int)])))
    x=np.asarray(z,dtype=np.float32)
    require(np.isfinite(x).all(),'source features')
    return x


def groups(site,g):
    if site.rec:
        c=site.rec.subject.primary.word.c
        lhs=tuple(c.operands[0])
        rhs=tuple(c.operands[1])
        ctrl=tuple(c.ctrl)
        require(all(1<=i<=g.n for i in lhs+rhs+ctrl),'processor ports')
    elif site.d:
        lhs,rhs,ctrl=site.d.axes()
    else:
        m=(len(site.values)-1).bit_length()
        ctrl=tuple(range(1,m+1))
        lhs=tuple(range(1+m,1+m+site.w))
        rhs=tuple(range(1+m+site.w,1+m+2*site.w))
    k=site.w.bit_length()-1
    return (ctrl,lhs[:k],lhs[k:-1],lhs[-1:],rhs[:k],rhs[k:-1],rhs[-1:])


def paths(site,g):
    """Reverse path propagation with a small load-dependent gate increment.

    An unweighted level count obscures late shared controls and boundary
    fan-out. These structural features are never substitutes for STA.
    """
    n=len(g.gates)
    fan=[0]*n
    for a,b in g.gates[g.n+1:]:
        fan[a>>1]+=1
        fan[b>>1]+=1
    remote=[-1.]*n
    depth=[-1]*n
    for q in g.out:
        i=q>>1
        fan[i]+=1
        depth[i]=0
        remote[i]=0.
    delay=(.50+.37*np.log1p(fan)+.021*np.array(fan)).tolist()
    for i in reversed(range(g.n+1,n)):
        a,b=g.gates[i]
        if depth[i]<0:continue
        for j in (a>>1,b>>1):
            depth[j]=max(depth[j],depth[i]+1)
            remote[j]=max(remote[j],remote[i]+delay[j])
    v=[]
    for values in (fan,depth,remote):
        arr=np.asarray(values,dtype=float)
        for pins in groups(site,g):
            q=arr[list(pins)]
            v.extend([q.min(),q.mean(),q.max(),q.std()])
        z=arr[g.n+1:]
        v.extend([z.mean(),z.std(),z.max(),*np.quantile(z,[.90,.97,.99])])
    return np.asarray(v,np.float32)


def observe(site,g):
    x=np.concatenate((feature(g),paths(site,g))).astype(np.float32)
    require(np.isfinite(x).all(),'candidate descriptors')
    return x


def proxies(x):return controls(x[:,:SIZE])


def normalize(x):
    u=x[:,:SIZE]
    return np.hstack((clean(u),np.log1p(x[:,SIZE:].clip(0)),np.log1p(controls(u))))

