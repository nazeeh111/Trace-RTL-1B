"""Inference with row-conditioned hidden signals.

Packing a learned set does not hand the solver a teacher program or its
price. Completion and the gate-by-gate exhaustive interpreter always use
the original (potentially correlated) joint relation. There is no
acceptance based on predicted area or predicted sensitivity.
"""
from learn import (Path,sha,raw,check,np,cpu,resource,Counter,freeze,argparse,json,
          torch,Blueprint,restore,accelerated,K)
from embeddings import contextual,network
from material import bits,defaultdict
from witness import (tm,arrays,empty,Settings,C,lru_cache,Problem,Solution,portable,
                    prior,shape,task)
from guided_solver import guidance
from specification import signed
import learn


def code():return sha(Path(__file__).read_bytes()+guidance().encode()+learn.code().encode())


@lru_cache(1)
def engine():
    q=C.CDLL(str(Path(__file__).resolve().with_name('_guide.so')))
    q.design.argtypes=[C.c_int,C.c_void_p,C.c_void_p]+[C.c_int]*10+[C.c_void_p]*5
    q.design.restype=C.c_int
    return q


def package(output,m,feedback=True,ablation='normal'):
    truth,sense,inc=output
    b=len(inc)
    check(truth.shape==sense.shape==(b,K,m) and inc.shape==(b,K) and
          all(q.isfinite().all() for q in output),'predictor output')
    def signs(z):
        return np.packbits((z>0).cpu().numpy(),axis=2,bitorder='little')
    u=signs(truth)
    v=signs(sense)
    confidence=inc.sigmoid()*(2*truth.sigmoid()-1).abs().mean(2)
    w=torch.round(confidence*1024.).int().numpy()
    mask=(1<<m)-1
    result=[]
    for i in range(b):
        buckets={}
        for j in range(K):
            a=signed(int.from_bytes(u[i,j].tobytes(),'little'),mask)
            c=int.from_bytes(v[i,j].tobytes(),'little') if feedback else 0
            if a and w[i,j]>=32:
                buckets[a]=max(buckets.get(a,(0,0)),(int(w[i,j]),c))
        row=[(a,c,h) for a,(h,c) in sorted(buckets.items())]
        if ablation=='uniform':
            row=[(a,0,1024) for a,c,h in row]
        if ablation=='permute':
            # Same occupancy and joint truth/importance counts, wrong
            # assignments. A cardinality-dependent, fixed permutation.
            order=np.random.default_rng(34576+m).permutation(m).tolist()
            def change(x):return sum(((x>>k)&1)<<j for j,k in enumerate(order))
            row=[(change(a),change(c),h) for a,c,h in row]
        check(ablation in ('normal','uniform','permute'),'unknown treatment')
        result.append(row)
    return result


def packed(batch,plans):
    data=np.zeros((len(batch),K,9),np.uint64)
    for i,(p,o) in enumerate(zip(batch,plans,strict=True)):
        check(len(o)<=K,'excess proposals')
        for j,(v,c,h) in enumerate(o):
            check(0<=v<=p.mask and 0<=c<=p.mask and 0<=h<=1024,'invalid plan')
            data[i,j,:8]=np.frombuffer(int(v).to_bytes(32,'little')+int(c).to_bytes(32,'little'),
                                       dtype=np.uint64)
            data[i,j,8]=h
    return data


@torch.inference_mode()
def predict(batch,z,rank,net,ablation='normal',feedback=True):
    # Match training tensor precision and group only by domain size.
    b=len(batch)
    check(1<=b<=256,'inference count')
    n=len(batch[0].inputs)
    out=[None]*b
    groups=defaultdict(list)
    for j,p in enumerate(batch):
        check(len(p.inputs)==n and p.mask>0 and p.mask&(p.mask+1)==0 and
              p.mask.bit_length()<=256,'input schema')
        groups[p.mask.bit_length()].append(j)
    with accelerated():
        for m,ids in sorted(groups.items()):
            def features(name):
                w=[v for i in ids for v in getattr(batch[i],name)]
                t=bits(w,m).reshape(len(ids),-1,m).transpose(0,2,1)
                return torch.from_numpy(t).float()*2-1
            x=features('inputs')
            y=features('allowed')
            q=net(x,y,torch.from_numpy(z[ids].astype(np.float16)),torch.from_numpy(rank[ids]))
            for i,r in zip(ids,package(q,m,feedback,ablation),strict=True):out[i]=r
    return out


def explore(batch,limit,mode,score,plans,mix,root=16,width=64,slots=128,audit=False):
    b=len(batch)
    n=len(batch[0].inputs)
    check(1<=b<=256 and 2<=n<=10 and 1<=limit<=10 and mode in (0,1) and
          1<=slots<=2048 and type(mix)==int and -512<=mix<=512 and
          score.shape==(b,n*(n-1)*10) and score.dtype==np.int32 and
          score.flags.c_contiguous and score.min()>=-4096 and score.max()<=0,'search input')
    settings=Settings(width,0,0,0,root,(0,1))
    settings.check()
    x=arrays(batch)
    goals=packed(batch,plans)
    w=empty()
    data=np.zeros((b,slots+1,34),np.int32)
    counts=np.zeros((b,9),np.uint64)
    stats=np.zeros((b,2),np.uint64)
    status=engine().design(mix,goals.ctypes.data,stats.ctypes.data,b,n,limit,width,mode,slots,
                    0,0,0,root,*(a.ctypes.data for a in [x,w,score,data,counts]))
    check(status==1,'latent search '+str(status))
    if audit and mix==0:
        refs=list(tm.stream(batch,limit,mode,score,w,settings,slots))
    for i,(q,v) in enumerate(zip(batch,data,strict=True)):
        c=counts[i].tolist()
        best=tm.build(q,v[0]) if v[0,0]>=0 else None
        check((best is not None)==(c[4]>0)==(c[7]>0) and c[7]==min(c[8],slots),'completion count')
        pool=[tm.build(q,v[j+1]) for j in range(c[7])]
        check(len(pool)==len(set(pool)),'repeated capture')
        if best is not None and c[8]<=slots:check(best in pool,'missing primary')
        if audit and mix==0:
            check((best,pool,c)==refs[i] and not stats[i].any(),'zero-scale change')
        yield best,pool,c,stats[i].tolist()

def unit():
    """Exercise the native boundary with exact and set-valued relations."""
    from specification import parts,axes
    import random
    freeze()
    rng=random.Random(55128)
    net=Blueprint(width=48).eval()
    tried=changed=examined=0
    for n in (2,4,6,8,10):
        base,rows=axes(n)
        probs=[]
        for j in range(3):
            m=min(256,base.bit_length())
            if j==1:m=max(4,3*m//4)
            mask=(1<<m)-1
            inputs=tuple(v&mask for v in rows) if n<=8 else tuple(rng.getrandbits(m) for _ in range(n))
            u=(inputs[0]^inputs[-1])&inputs[1]
            v=(inputs[-2]|inputs[1])^inputs[n//2]
            if n>3:v^=inputs[0]&inputs[2]
            y=list(parts(u,v,mask))
            if j==2:
                for a in range(4):y[a]|=rng.getrandbits(m)&rng.getrandbits(m)
            p=Problem(inputs,tuple(y),mask)
            check(p.valid(u,v),'bad synthetic truth table')
            probs.append(p)
        z=np.zeros((len(probs),2*n,48),np.float32)
        score=-np.random.default_rng(55128+n).integers(0,2048,(len(probs),10*n*(n-1)),dtype=np.int32)
        proposals=predict(probs,z,score,net)
        for i,p in enumerate(probs):
            proposals[i]=[(p.inputs[0]^p.inputs[-1],p.mask,1024)]+proposals[i][:K-1]
        for mode in (0,1):
            for root in (0,16):
                sets=[]
                for strength in (0,144):
                    found=list(explore(probs,10,mode,score,proposals,strength,root=root,width=8,slots=16,audit=True))
                    sets.append([(b,g) for b,g,_,_ in found])
                    examined+=sum(c[0] for b,g,t,c in found)
                tried+=len(probs)
                changed+=sum(x!=y for x,y in zip(*sets))
    check(tried==60 and examined>0 and changed>0,'inactive solver')
    print('matched',tried,'ranked',examined,'changed',changed,flush=True)


if __name__=='__main__':unit()
