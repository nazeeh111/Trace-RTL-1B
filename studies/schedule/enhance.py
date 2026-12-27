"""Insert a separately verified enumeration winner into the signed choice set."""
from precedence import (ROOT,Path,code as execution,sha,schedule,confirm,project,unpack,
                        np,check,defaultdict,Counter)
from fast_policy import torch
from rollout import prices

CAP=32768
MODES=('learned','cell','consume','flat','no_growth')


def code():return sha(Path(__file__).read_bytes()+execution().encode())


def config(mode):
    check(mode in MODES,'ordering')
    return dict(code=code(),ordering=mode,transitions=CAP,canonical=2,horizon=7)


@torch.inference_mode()
def values(policy,mode,cases,n):
    if mode=='flat':return None
    if mode in ('cell','consume'):
        ids=np.arange(10*n*(n-1))
        keep=np.array([0.,1,1,2])[ids%4]
        op=ids//4%5
        cell=(op==4)*4.+((op==1)|(op==2))*1.
        rank=-cell-.4*keep if mode=='cell' else -keep-.03*cell
        return np.broadcast_to(rank,(len(cases),len(rank))).astype(np.float32)
    z,h,legal=policy.score([(p.inputs,p) for p in cases])
    check(h is not None,'need a joint rank')
    return np.where(legal,z[:,:,None]+h,-1.e4).reshape(len(cases),-1).astype(np.float32)


def augment(policy,mode,requests,plans):
    check(len(requests)==len(plans) and mode in MODES,'schedule requests')
    groups=defaultdict(list)
    metrics=Counter()
    for i,(p,limit) in enumerate(requests):
        n=len(p.inputs)
        if 2<=n<=8 and 0<=limit<=7:groups[n,limit].append(i)
        else:metrics['order_skipped']+=1
    winners={}
    for (n,limit),ids in sorted(groups.items()):
        cases=[requests[j][0] for j in ids]
        rows=project(cases)
        priority=values(policy,mode,cases,n)
        status,stats=schedule(rows,n,priority,cap=CAP,limit=limit,monotone=mode=='no_growth')
        confirm(cases,status)
        metrics.update(order_trials=len(cases),order_candidates=int(stats[:,0].sum()),
                       order_stopped=int(stats[:,10].sum()))
        for i,row in zip(ids,status,strict=True):
            a=unpack(row)
            if a is not None and a not in plans[i]:
                winners[i]=(a,int(row[1]))
    if winners:
        costs=prices([(requests[i][0],plans[i]) for i in winners])
        for (i,(entry,value)),q in zip(winners.items(),costs,strict=True):
            prior=plans[i]
            after=[entry,*prior]
            ids=sorted(range(len(after)),key=lambda j:([value,*q][j],len(after[j].gates),j))
            plans[i]=[after[k] for k in ids[:3]]
            metrics.update(order_unique=1,order_changed=int(entry in plans[i]),
                           order_cheaper=int(bool(q) and min(q)>value),order_rescue=int(not q))
    return metrics
