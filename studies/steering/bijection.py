"""Controlled permutations for vector synthesis.

Given a pivot bit and any permutation P of the other bits' row numbers,
pair lower row i with upper row P(i). Use the pivot to build shared
switches. When the pivot is one the residual address must apply the
inverse permutation. These predicate gates count in the full network.
The optimizer may learn nonlinear P directly using bipartite assignment.
"""
from routing import (np,Path,Graph,Table,sha,raw,lru_cache,check,layout,bitlist,selector,
                     uniform,render,verify,emit)
from weave import truth
from assembler import assign,signature as matching
from link_policy import scores,code as policy,restore,torch
from alternatives import summary,risk,version
from oracle import DP,revision
from collections import Counter
import time


def code():
    return sha(Path(__file__).read_bytes()+(version()+revision()+matching()+policy()).encode())


@lru_cache(64)
def distance(m):
    vals=np.arange(m,dtype=np.int32)
    pop=np.array([i.bit_count() for i in range(m)],np.float32)
    return pop[vals[:,None]^vals[None,:]]


def switch(t,pivot,perm,reverse=False):
    k=t.selectors
    m=1<<(k-1)
    check(k>=2 and 0<=pivot<k and sorted(perm)==list(range(m)),'invalid switch')
    idx=layout(k,1<<pivot,0)[2]
    u,v=idx[:,0],idx[:,1]
    if reverse:u,v=v,u
    perm=np.asarray(perm,np.int32)
    label=np.zeros(2*m,np.int32)
    label[u]=np.arange(m)
    label[v[perm]]=np.arange(m)
    g=Graph(t.inputs+k)
    controls=tuple(2*(t.inputs+j+1) for j in range(k))
    active=controls[pivot]^int(reverse)
    cache={}
    keys=tuple(selector(g,controls,truth(label>>j&1),cache) for j in range(k-1))
    control=len(g.gates)-g.n-1
    a=t.data[u].tolist()
    b=t.data[v[perm]].tolist()
    result=np.array([[g.MUX(active,x,y) for x,y in zip(low,high,strict=True)]
                     for low,high in zip(a,b,strict=True)],np.int32)
    return g,keys,result,control


def construct(t,pivot,perm,reverse=False,tail=None):
    g,keys,data,decoder=switch(t,pivot,perm,reverse)
    if tail is None:tail=DP(data).best[1]
    gates=len(g.gates)-g.n-1-decoder
    g.out=render(g,keys,data,tail)
    h=verify(t,g.prune())
    return h,dict(pivot=pivot,perm=list(map(int,perm)),reverse=bool(reverse),tail=tail,
                  decoder=decoder,gates=gates,graph=sha(h.binary()))


def replay(t,record):
    g,r=construct(t,**{k:record[k] for k in ('pivot','perm','reverse','tail')})
    check(raw(r)==raw(record),'changed permutation program')
    return g


def edges(t,score,pivot):
    idx=layout(t.selectors,1<<pivot,0)[2]
    return score[np.ix_(idx[:,0],idx[:,1])]


def weights(matrix,penalty):
    # Scale each network's predictions by the same within-pivot statistic.
    d=distance(len(matrix))
    centered=matrix-matrix.mean(axis=0,keepdims=True)
    centered-=centered.mean(axis=1,keepdims=True)
    value=centered/max(.0001,float(centered.std()))
    return value-penalty*d


def candidates(t,score,penalties=(0.,.6),flip=True):
    m=len(t.data)//2
    for pivot in range(t.selectors):
        block=edges(t,score,pivot)
        seen=set()
        for penalty in penalties:
            fwd=assign(weights(block,penalty))
            check(np.sort(fwd).tolist()==list(range(m)),'matching')
            for rev in range(1+int(flip)):
                choice=tuple((fwd if not rev else np.argsort(fwd)).tolist())
                if (choice,rev) in seen:continue
                seen.add((choice,rev))
                yield pivot,choice,bool(rev),penalty


def propose(t,policy,*,penalties=(0.,.6),take=1,flip=False,shuffle=False,
            price=None,allow_axis=True):
    start=time.process_time()
    check(t.selectors<=7 and 1<=take<=8,'budget')
    pool={}
    def add(g,program,meta):
        h=sha(g.binary())
        if h in pool:return
        profile=summary(g)
        pool[h]=(g,dict(code=program,profile=profile,graph=h,meta=meta,cost=risk(profile)))
    if allow_axis or t.selectors==1:
        plan=DP(t.data).best[1]
        add(verify(t,emit(t,plan)),plan,dict(mode='axis'))
    trials=0
    if t.selectors>1:
        score=scores(policy,t.data)
        if shuffle:
            p=np.random.default_rng(834).permutation(len(score))
            score=score[p][:,p]
        for j,perm,rev,penalty in candidates(t,score,penalties,flip):
            trials+=1
            g,program=construct(t,j,perm,rev)
            add(g,program,dict(mode='free',penalty=penalty))
    if price is not None:
        from cell_model import predict,risk as objective
        a,s=predict(price,[x[0] for x in pool.values()],t.inputs)
        for (g,r),v in zip(pool.values(),objective(a,s).tolist(),strict=True):r['cost']=float(v)
    chosen=sorted(pool.values(),key=lambda x:x[1]['cost'])[:take]
    return chosen,dict(seconds=time.process_time()-start,trials=trials,distinct=len(pool))


def test():
    from tablegen import FAMILIES,create
    stats=Counter()
    rng=np.random.default_rng(561)
    start=time.process_time()
    for family in FAMILIES['train']:
        for i in range(4):
            t=create(family,i)
            if t is None:continue
            pivot=i%t.selectors
            perm=rng.permutation(len(t.data)//2)
            for rev in (False,True):
                g,program=construct(t,pivot,perm,rev)
                check(replay(t,program).binary()==g.binary(),'replay')
                stats.update(circuits=1,permutations=len(perm))
                duplicate=perm.copy()
                duplicate[0]=duplicate[1]
                try:switch(t,pivot,duplicate)
                except ValueError:stats.update(corrupt=1)
                else:raise ValueError('alias')
            j=i%(t.selectors-1)
            bit=j+int(j>=pivot)
            perm=tuple(a^(1<<j) for a in range(len(t.data)//2))
            g,r=construct(t,pivot,perm,False,uniform(t.selectors-1))
            q=verify(t,emit(t,((1<<pivot,1<<bit),)+uniform(t.selectors-1)))
            stats.update(affine=1,equal_length=int(g.score()[0]==q.score()[0]))
    print(dict(stats),time.process_time()-start)


if __name__=='__main__':test()
