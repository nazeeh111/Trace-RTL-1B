"""Generate complete two-output programs by recurrent cofactor prediction.

Search operates on the live columns of a projected joint truth table.
A proposal is returned only when unrestricted replay of the original
relation succeeds. Absence of a proposal never certifies infeasibility.
"""
from racer_run import Runtime,restore,code as model_code
from portfolio import Solution,truth_rows,check,np,C,lru_cache,Path,HERE,sha
import time
import json


MODES={'order':0,'rule':1,'recurrent':2,'first':3}
FIELDS=('transitions','compatible','drop_tests','supports','terminals','first','accepted','cut',
        'horizon','discovered','calls','ranked','timeout','nanoseconds','encoded','nodes','limited','available')


def code():
    return sha(b''.join((HERE/k).read_bytes() for k in ('author.cpp','author.py'))+model_code().encode())


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_author.so'))
    d=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    lib.write_programs.argtypes=[C.c_int]*5+[C.c_uint64]*2+[C.c_int]*3+[d(np.float32),d(np.uint8),
                                     d(np.int32),d(np.int32),d(np.uint64)]
    lib.write_programs.restype=C.c_int
    return lib


def propose(batch,limits,mode,net=None,*,fan=1,iterate=False,cap=65536,micros=0):
    b=len(batch)
    check(1<=b<=1024 and all(type(x) is int for x in (fan,cap,micros))
          and 1<=fan<=560 and 1<=cap<2**48 and 0<=micros<2**35
          and type(iterate) is bool and mode in MODES,'bounds')
    check((net is None)==(MODES[mode]<2),'model assignment')
    n=len(batch[0].inputs)
    check(2<=n<=8 and len(limits)==b and all(type(d) is int and 0<=d<=7 for d in limits),'problem bounds')
    src=truth_rows(batch,n)
    width=net.width if net is not None else 0
    point=net is not None and net.mode=='point'
    weights=net.weights if net is not None else np.empty(1,np.float32)
    limits=np.asarray(limits,dtype=np.int32,order='C')
    state=np.empty((b,24),np.int32)
    stats=np.empty((b,len(FIELDS)),np.uint64)
    check(src.shape==(b,1<<n) and native().write_programs(b,n,MODES[mode],fan,int(iterate),
          cap,micros*1000,width,int(point),weights.size,weights,src,limits,state,stats)==1,'native decode')
    proposals=[]
    for p,row,s,limit in zip(batch,state.tolist(),stats.tolist(),limits,strict=True):
        info=dict(zip(FIELDS,s,strict=True))
        check(info['accepted']<=info['discovered']<=1 and info['transitions']<=cap and
              not (info['cut'] and info['accepted']) and
              (not micros or not info['accepted'] or info['nanoseconds']<micros*1000),'budget')
        plan=None
        if info['accepted']:
            d=row[0]
            check(0<=d<=limit,'program length')
            plan=Solution(tuple(tuple(row[i:i+3]) for i in range(1,3*d+1,3)),
                          tuple(row[22:24])).verify(p)
            check(plan.prune(n)==plan,'unused gate')
        proposals.append((plan,info))
    return proposals


def test():
    from twins import example
    from racer import torch,Network
    from lifetime import solve,axes,parts,Problem
    from collections import Counter
    torch.set_num_threads(1)
    torch.manual_seed(163)
    model=Runtime(Network())
    counts=Counter()
    for n,size in ((2,10),(3,32),(4,24),(5,12),(6,8),(7,6),(8,6)):
        batch=[example(n,i%5+1,i+169,i%2==0) for i in range(size)]
        m,x=axes(n)
        batch.extend([Problem(x,(m,m,m,m),m),Problem(x,parts(x[0],m,m),m),
                      Problem(x,parts(x[0]^x[1],x[1],m),m)])
        d,*_=solve(batch,4)
        for mode in MODES:
            for fan,iterate,cap,us in ((1,False,1024,0),(8,True,32768,0),(64,False,2,0),(32,True,100000,1)):
                group=propose(batch,[5]*len(batch),mode,model if MODES[mode]>=2 else None,
                              fan=fan,iterate=iterate,cap=cap,micros=us)
                for j,(plan,stats) in enumerate(group):
                    counts['attempts']+=1
                    counts['timeouts']+=stats['timeout']
                    counts['cut']+=stats['cut']
                    if plan is not None:
                        counts['checked']+=1
                        if d[j]==-1:check(len(plan.gates)>4,'shorter than proof')
                        if d[j]>=0:check(len(plan.gates)>=d[j],'shorter than known optimum')
                        if stats['calls']>1:counts['multistep']+=1
                        if not iterate and fan==1:check(stats['compatible']==len(plan.gates),'greedy')
    check(counts['checked'] and counts['multistep'] and counts['cut'] and counts['timeouts'],'test coverage')
    print(json.dumps(dict(counts)))


if __name__=='__main__':test()
