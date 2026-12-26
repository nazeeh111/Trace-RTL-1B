"""Compare exact cell-first and length-first training targets.

Report only horizons searched to completion. A larger bound proves
nothing on the unfinished layer, even if it supplied a cheaper witness.
"""
from lifetime import (np,Path,HERE,C,check,lru_cache,sha,prices,truth_rows,
                      Solution,Problem,axes,actions,solve,map_all,replay,parts,
                      code as lengths)
from collections import Counter
from project import contract
import time
import json


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'dominance.cpp').read_bytes()+
               (HERE/'project.py').read_bytes()+lengths().encode())


@lru_cache(None)
def library():
    api=C.CDLL(str(HERE/'_dominance.so'))
    arg=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    api.alternative_frontier.argtypes=[C.c_int]*3+[C.c_uint64]*2+[
        arg(np.uint8),arg(np.int32),arg(np.int32),arg(np.uint8),arg(np.uint64)]
    api.alternative_frontier.restype=C.c_int
    return api


def ready(n,a):
    uses=Counter(v>>1 for v in a.roots if v>=0)
    for i,j,_ in a.gates:uses.update((i,j))
    pos={q:t for t,q in enumerate(actions(n))}
    return sorted({pos[q]*4+int(uses[q[0]]>1)+2*int(uses[q[1]]>1)
                   for q in a.gates if q[1]<n})


def synthesize(batch,horizon=7,budget=120000,extra=40000):
    b=len(batch)
    check(0<b<=1024 and type(horizon) is int and 0<=horizon<=7 and
          1<=budget<2**48 and 0<=extra<2**48,'solver bounds')
    n=len(batch[0].inputs)
    check(2<=n<=8 and all(len(p.inputs)==n for p in batch),'input width')
    projected=[contract(q,q.inputs,False)[0] for q in batch]
    check(all(projected),'infeasible projection')
    rows=truth_rows(projected,n)
    state=np.empty((b,29),np.int32)
    masks=np.empty((b,n*(n-1)*10),np.uint8)
    stats=np.empty((b,6),np.uint64)
    check(library().alternative_frontier(b,n,horizon,budget,extra,rows,prices(),state,masks,stats)==1,'native')
    payments=[]
    result=[]
    for i,row in enumerate(state.tolist()):
        ds,cs,d,c,last,hit=row[:6]
        a=None
        check(-1<=last<=horizon and hit==int(last<horizon) and
              stats[i,0]<=budget+extra+1,'bad cutoff')
        check(int(masks[i].max())<=3,'label type')
        left=np.flatnonzero(masks[i]&1).tolist()
        right=np.flatnonzero(masks[i]&2).tolist()
        if d<0:check(ds==d==c==cs==-1 and not left and not right,'spurious labels')
        else:
            check(0<=ds<=d<=last and 0<=c<=cs and (d==ds)==(c==cs) and
                  (d>0)==bool(right) and (ds>0)==bool(left),'cost or depth')
            check(d>ds or left==right,'inconsistent joint labels')
            a=Solution(tuple(tuple(row[j:j+3]) for j in range(6,6+3*d,3)),tuple(row[27:29]))
            a.verify(projected[i]).verify(batch[i])
            check(a==a.prune(n) and set(ready(n,a))<=set(right),'missing witness')
            payments.append((i,a))
        result.append((ds,cs,d,c,last,left,right,a))
    if payments:
        assigned=map_all([(n,a) for i,a in payments])
        for (i,a),mapping in zip(payments,assigned,strict=True):
            check(replay(batch[i],a,mapping)==result[i][3],'incorrect cell assignment')
    return result,stats


def reduced(n,d,ops=()):
    """Small independent exhaustive check without projection or symmetry."""
    if len(ops)==d:
        used={v for g in ops for v in g[:2]}
        required=set(range(n,n+d))-used
        if len(required)>2:return
        for a in range(-2,2*(n+d)):
            for b in range(-2,2*(n+d)):
                if not required-{a>>1,b>>1}:yield Solution(ops,(a,b))
        return
    for gate in actions(n+len(ops)):
        yield from reduced(n,d,ops+(gate,))


def check_two(horizon):
    n=2
    m,x=axes(n)
    ref=Problem(x,(m,)*4,m)
    byvalue={}
    total=0
    for d in range(horizon+1):
        versions=list(reduced(n,d))
        for i in range(0,len(versions),4096):
            block=versions[i:i+4096]
            assigned=map_all([(n,a) for a in block])
            for a,z in zip(block,assigned,strict=True):
                value=a.run(ref)
                store=byvalue.setdefault(value,{})
                cost=int(z[0])
                if d not in store or store[d][0]>cost:
                    store[d]=(cost,set())
                if store[d][0]==cost:store[d][1].update(ready(n,a))
            total+=len(block)
    rows=[Problem(x,parts(a,b,m),m) for a in range(m+1) for b in range(m+1)]
    rows.extend(Problem(x,tuple(left|right for left,right in zip(p.allowed,q.allowed)),m)
                for p,q in zip(rows[:256],rows[31:256]))
    answers,_=synthesize(rows,horizon,10000000,10000000)
    for p,(ds,cs,d,c,last,left,right,a) in zip(rows,answers,strict=True):
        shell={}
        for val,table in byvalue.items():
            if p.valid(*val):
                for length,(cost,labels) in table.items():
                    shell.setdefault((length,cost),set()).update(labels)
        check(last==horizon and bool(shell)==(ds>=0),'coverage')
        if not shell:continue
        first=min(shell);best=min(shell,key=lambda row:row[::-1])
        check(first==(ds,cs) and best==(d,c) and shell[first]==set(left)
              and shell[best]==set(right),'incorrect joint optimum')
    return dict(circuits=total,relations=len(rows),longer=sum(u[0]<u[2] for u in answers))


def test():
    from twins import example
    start=time.process_time()
    report=check_two(3)
    stats=Counter()
    for n in range(2,9):
        cases=[example(n,1+k%4,9971+k,k%2) for k in range(32)]
        for budget,extra in ((1,0),(200000,15000)):
            results,_=synthesize(cases,5,budget,extra)
            old,_,costs,witnesses,_,_=solve(cases,5,budget)
            for i,(ds,cs,d,c,end,left,right,a) in enumerate(results):
                if old[i]==-3 or (ds<0 and end<5):
                    stats['truncated']+=1
                    continue
                check(ds==old[i],'shortest length')
                if ds>0:
                    check(cs==costs[i].min() and {z//4 for z in left}==
                          set(np.flatnonzero(costs[i]==cs)),'gate-only labels')
                    stats.update(solved=1,targets=len(left),longer=int(d>ds))
                else:stats['other']+=1
    print(json.dumps(dict(independent=report,prior=stats,cpu=time.process_time()-start)))


if __name__=='__main__':test()
