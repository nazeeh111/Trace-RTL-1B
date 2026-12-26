"""Anytime, policy-ordered discovery of alternative two-output programs.

No cost or optimality labels escape this search. The independent verifier
checks every proposal against the original joint relation.
"""
from lifetime import check,HERE,sha,truth_rows,C,np,lru_cache,Solution,code as lifetime_code
from pathlib import Path
from collections import Counter,defaultdict


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'portfolio.cpp').read_bytes()+lifetime_code().encode())


@lru_cache(None)
def native():
    api=C.CDLL(str(HERE/'_portfolio.so'))
    d=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    api.alternatives.argtypes=[C.c_int]*4+[C.c_uint64,d(np.uint8),d(np.int32),
                                              d(np.int32),d(np.int32),d(np.uint64)]
    api.alternatives.restype=C.c_int
    return api


FIELDS=('queries','compatible','deletions','supports','terminals','first','programs','cap','horizon','quota')


def sample(batch,limits,ranks=None,cap=200000,extra=1,quota=8):
    b=len(batch)
    check(1<=b<=1024 and all(type(v) is int for v in (cap,extra,quota)) and
          1<=cap<2**48 and 0<=extra<=2 and 1<=quota<=64,'bounds')
    n=len(batch[0].inputs)
    check(2<=n<=8 and len(limits)==b and all(type(v) is int and 0<=v<=7 for v in limits),'width')
    src=truth_rows(batch,n)
    count=n*(n-1)*5//2
    if ranks is None:ranks=np.broadcast_to(np.arange(count),(b,count))
    check(ranks.shape==(b,count) and src.shape==(b,1<<n),'shape')
    values=np.ascontiguousarray(limits,dtype=np.int32)
    ranks=np.ascontiguousarray(ranks,dtype=np.int32)
    out=np.empty((b,64,24),np.int32)
    stats=np.empty((b,len(FIELDS)),np.uint64)
    check(native().alternatives(b,n,extra,quota,cap,src,values,ranks,out,stats)==1,'search failed')
    results=[]
    for i,(p,row) in enumerate(zip(batch,stats.tolist(),strict=True)):
        info=dict(zip(FIELDS,row,strict=True))
        check(info['queries']<=cap and (not info['cap'] or info['queries']==cap)
            and info['first']<=info['queries'] and info['horizon']<=limits[i],'invalid counts')
        seq=[]
        for v in out[i,:info['programs']].tolist():
            gates=tuple(tuple(v[t:t+3]) for t in range(1,3*v[0]+1,3))
            a=Solution(gates,tuple(v[22:24])).verify(p)
            check(a==a.prune(n) and 0<=v[0]<=limits[i] and
                    (not seq or len(seq[-1].gates)<=v[0]<=len(seq[0].gates)+extra),'invalid witness')
            seq.append(a)
        check(len(seq)==len(set(seq)),'repeated program')
        results.append((seq,info))
    return results


def generate(requests,model=None,**opts):
    """Batch a single root neural call per width, without any witness inputs."""
    groups=defaultdict(list)
    for i,(p,limit) in enumerate(requests):
        groups[len(p.inputs)].append((i,p,limit))
    answer=[None]*len(requests)
    for n,rows in sorted(groups.items()):
        for lo in range(0,len(rows),256):
            idx,batch,limits=zip(*rows[lo:lo+256])
            ranks=None
            if model is not None:
                from operand import address
                from shrink import oracle
                y,_=oracle([(p.inputs,p) for p in batch],model,np.random.default_rng(829),.55)
                scores=y[:,address(n)]
                check(np.isfinite(scores).all(),'nonfinite policy')
                ranks=np.argsort(np.argsort(-scores,kind='stable'),kind='stable')
            for i,result in zip(idx,sample(batch,limits,ranks,**opts),strict=True):
                answer[i]=result
    return answer


def test():
    from lifetime import solve
    from twins import example
    counts=Counter()
    rng=np.random.default_rng(123)
    for n,b in ((2,12),(3,95),(4,70),(5,30),(6,10),(7,4),(8,4)):
        batch=[example(n,j%6+1,j+854,j%3==1) for j in range(b)]
        labels=solve(batch,5)
        ranks=rng.random((b,n*(n-1)*5//2)).argsort(axis=1)
        for order in (ranks,None):
            group=sample(batch,[5]*b,order,3000000,1,5)
            for j,(seq,info) in enumerate(group):
                d=labels[0][j]
                counts['verified']+=len(seq)
                counts['longer']+=sum(len(x.gates)>d for x in seq)
                if d!=-3 and (seq or not info['cap']):
                    counts['compared']+=1
                    check((len(seq[0].gates) if seq else -1)==d,'horizon')
        for seq,info in sample(batch,[7]*b,ranks,17,2,6):
            counts['cap']+=info['cap']
            counts['cap_with_witness']+=int(bool(seq) and info['cap'])
    check(all(counts.values()),'coverage')
    print(dict(counts))


if __name__=='__main__':test()
