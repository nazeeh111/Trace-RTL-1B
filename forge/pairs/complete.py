"""End-to-end formal program recovery on held-out synthetic subcircuits.

The boundary uses aligned divisors from training-data construction. That
privileged boundary is shared by every arm. This diagnostic measures solving
a specified cut, never the ability to find it or whole-design area.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,time,zlib,resource,os
import torch
from align import Arena,read_db,truth,lit,as_bytes,B,N,M,sha
from bind import Conditional
from cache import unpack
import numpy as np
from build import Task,decode,verify,load_model

def reconstruct(case,allowed):
    pool=None
    records=[s for s in case['scores'] if s['digest'] in allowed and s['area']>0]
    valid=[s for s in records if s['slack'] is not None and s['slack']>=0]
    best=min(valid,key=lambda s:(s['area'],-s['slack'],s['digest']))
    pairs=[s for s in records if s['slack'] is not None and s['area']>best['area']*1.002]
    pool=Arena(len(best['pre'][0]))
    pool.read(best['pre'])
    for x in sorted(pairs,key=lambda s:-s['area']):pool.read(x['pre'])
    return pool

def prove(pool,site,program):
    """Return None for unknown, False for UNSAT and one witness otherwise."""
    root,observations=site
    steps,oi,neg=program
    signals=observations.copy()
    solver=pool.solver
    for i,j,kind in steps:
        a,b=signals[i],signals[j]
        if kind!=4:
            if kind&1:a=-a
            if kind&2:b=-b
        dst=max(len(pool.prev),solver.nof_vars()+1)
        for clause in truth('xor' if kind==4 else 'and',(a,b),dst):solver.add_clause(clause)
        signals.append(dst)
    prop=1 if oi<0 else signals[oi]
    if neg:prop=-prop
    if root==prop:return False
    for q in [[root,-prop],[-root,prop]]:
        solver.conf_budget(3000)
        sat=solver.solve_limited(assumptions=q)
        if sat is None:return None
        if sat:
            vals=set(solver.get_model())
            return tuple(int(i in vals) for i in observations+[root])
    return False

def trim(result):
    steps,index,neg=result
    live={index}
    for i,(a,b,k) in reversed(list(enumerate(steps,N))):
        if i in live:live.update([a,b])
    return sum(1 for v in live if v>=N),sum(17 if k==4 else 10 for i,(_,_,k) in enumerate(steps,N) if i in live)

def recover(model,pool,records,beam,attempts):
    pending={}
    for rec,data in records:
        root,leaves=rec['site']
        if b''.join(map(as_bytes,[pool.prev[i] for i in leaves+[root]]))!=data:
            raise ValueError('site reconstruction failed')
        source=rec['source'][:3]
        if prove(pool,rec['site'],source) is not False:raise ValueError('unverified source')
        budget=min(12,max(2,len(source[0])))
        task=Task(tuple(pool.prev[i] for i in leaves),pool.prev[root],M,budget)
        pending[rec['identity']]=(task,rec)
    cnt=Counter(n=len(pending))
    for attempt in range(attempts):
        if not pending:break
        answers,expanded=decode([item[0] for item in pending.values()],model,beam)
        cnt['expanded']+=expanded
        for ident,answer in zip(list(pending),answers):
            task,r=pending.pop(ident)
            if answer is None:cnt['unsolved']+=1;continue
            if not verify(task,answer):raise AssertionError('incorrect local program')
            w=prove(pool,r['site'],answer)
            if w is False:
                cnt['proved']+=1
                cnt['first']+=int(attempt==0)
                size,cost=trim(answer)
                base,raw=trim(r['source'][:3])
                cnt['gates_saved']+=base-size
                cnt['cost_saved']+=raw-cost
                cnt['improved']+=int(cost<raw)
                cnt['larger']+=int(cost>raw)
                cnt['first_improved']+=int(attempt==0 and cost<raw)
                continue
            if w is None:cnt['unknown']+=1;continue
            cnt['cex']+=1
            bit=task.care+1
            leaves=tuple(i|(bit if j else 0) for i,j in zip(task.leaves,w))
            goal=task.target|(bit if w[-1] else 0)
            pending[ident]=(Task(leaves,goal,task.care|bit,task.budget),r)
    cnt['exhausted']+=len(pending)
    if cnt['proved']+cnt['unsolved']+cnt['unknown']+cnt['exhausted']!=cnt['n']:
        raise ArithmeticError('incomplete accounting')
    return cnt

def measure(args):
    torch.set_num_threads(1)
    cases={}
    for blob, in read_db(args.labels,'select record from cases where seed<? order by seed',args.stop):
        d=json.loads(zlib.decompress(blob))
        if d['split']=='validation':cases[d['seed']]=d
    rows=[]
    for data,info in read_db(args.pairs,'select data,info from samples where seed<? order by seed,id',args.stop):
        r=json.loads(info)
        if r['seed'] in cases:rows.append((r,data))
    rows.sort(key=lambda x:x[0]['identity'])
    if args.count:rows=rows[:args.count]
    groups=defaultdict(lambda:defaultdict(list))
    for rec,data in rows:groups[rec['seed']][rec['src']].append((rec,data))
    ctx=dict()
    for k,x,y in read_db(args.context,'select digest,features,ctx from records where seed<?',args.stop):
        ctx[k]=(torch.from_numpy(np.frombuffer(x,np.float32).copy())[None],
                *(torch.from_numpy(a)[None] for a in unpack(y)))
    tag=dict(stop=args.stop,selection=sha(''.join(r['identity'] for r,_ in rows).encode()),n=len(rows),beam=args.beam,attempts=args.attempts)
    print('protocol',tag,flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,path in args.modes:
        control=dict(tag,model=path if not Path(path).is_file() else sha(Path(path).read_bytes()))
        model=Conditional(path) if name.startswith('adapt-') else load_model(path)
        dest=args.out/(name+'.json')
        result=dict(control=control,seeds={})
        if dest.is_file():
            result=json.loads(dest.read_text())
            if result['control']!=control:raise ValueError('stale checkpoint')
        total=Counter()
        for seed in sorted(groups):
            k=str(seed)
            if k not in result['seeds']:
                began=time.process_time();t=time.monotonic()
                pool=reconstruct(cases[seed],ctx)
                count=Counter()
                try:
                    for src,records in groups[seed].items():
                        net=model.bind(ctx[src]) if isinstance(model,Conditional) else model
                        count.update(recover(net,pool,records,args.beam,args.attempts))
                finally:pool.close()
                count['cpu']=time.process_time()-began
                count['wall']=time.monotonic()-t
                result['seeds'][k]=dict(count)
            total.update(result['seeds'][k])
            result['total']=dict(total)
            result['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            temp=dest.with_suffix('.partial')
            temp.write_text(json.dumps(result,indent=2)+'\n');os.replace(temp,dest)
        print(name,dict(total),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['labels','context','pairs','out']:p.add_argument(key,type=Path)
    p.add_argument('--modes',nargs=2,action='append',required=True)
    for k,n in [('stop',300),('count',0),('beam',4),('attempts',3)]:p.add_argument('--'+k,type=int,default=n)
    measure(p.parse_args())
