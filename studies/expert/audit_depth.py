"""Recompute the bounded development labels and compare independent solvers."""
from lifetime import solve,check,sha,actions,code
from twins import eligible
from root_data import stream,code as prior
from exhaust import stream as deep_stream,code as deep_code
from collections import Counter,defaultdict
from pathlib import Path
import sqlite3
import numpy as np
import json
import time
import resource
import argparse


def measured(path):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        tag,count,stats=db.execute("select tag,count,stats from splits where fold='dev'").fetchone()
        meta,cfg=db.execute('select * from meta').fetchone()
        cost,elapsed=db.execute("select sum(cpu),sum(wall) from chunks where fold='dev'").fetchone()
    return dict(code=meta,config=json.loads(cfg),tag=tag,count=count,totals=json.loads(stats),chunk_cpu=cost,chunk_wall=elapsed)


def run(a):
    t=time.process_time()
    w=time.monotonic()
    base=measured(a.old)
    recent=measured(a.new)
    check(prior()==base['code'] and recent['code']==deep_code(),'code identity')
    key=lambda x:{k:x['config'][k] for k in ('dev','stop')}
    check(key(base)==key(recent)==dict(dev=3072,stop=1190),'different sets')
    calls=Counter()
    groups=defaultdict(list)
    for early,late in zip(stream(a.old,a.source,'dev'),deep_stream(a.new,a.source,'dev'),strict=True):
        tag,p,inc,d,x,c,old=early
        check(early[:3]==late[:3],'identity')
        groups[len(p.inputs)].append((p,early[3:],late[3:]))
    clock=time.process_time()
    for n,rows in sorted(groups.items()):
        for j in range(0,len(rows),128):
            group=rows[j:j+128]
            depth,xors,costs,witness,stats,last=solve([p for p,_,_ in group],4,5000000)
            check(-3 not in depth,'unexpected bound at four')
            calls['queries']+=int(stats[:,0].sum())
            for i,(p,(d,x,c,v),(e,y,z,u)) in enumerate(group):
                k=int(depth[i])
                calls['tasks']+=1
                calls['depth_'+str(k)]+=1
                if eligible(p):
                    check(k==d,'distance disagreement')
                    calls['shared_domain']+=1
                    if d>=2:
                        check(np.array_equal(x,xors[i]) and np.array_equal(c,costs[i]),'action disagreement')
                        calls['joint_solutions']+=1
                        calls['action_entries']+=len(x)
                    else:calls['joint_misses']+=1
                else:
                    calls['other']+=1
                    calls['other_solutions']+=int(k>=0)
                if k>=0:
                    check(k==e and np.array_equal(y,xors[i]) and np.array_equal(z,costs[i]),'different short optimum')
                else:check(e>=5 or e<0,'unaccounted solution')
    calls['solver_cpu']=time.process_time()-clock
    check(calls['tasks']==base['count']==recent['count'],'missing examples')
    check(calls['joint_solutions']==base['totals']['solved'],'missing comparisons')
    report=dict(task='fixed synthetic development roots',old=base,lifetime=recent,audit=dict(calls),code=code(),
                script=sha(Path(__file__).read_bytes()),cpu=time.process_time()-t,wall=time.monotonic()-w,
                peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    print(json.dumps(dict(calls)))
    if a.compare:
        target=json.loads(a.out.read_text())
        for k in ('old','lifetime'):
            for q in ('config','tag','count','totals','code'):
                check(target[k][q]==report[k][q],('replay',k,q))
        for k,v in calls.items():
            if k!='solver_cpu':check(v==target['audit'][k],'replay counts')
        check(target['code']==report['code'] and target['script']==report['script'],'audit changed')
        print('reproduced label identities and all non-timing counts')
    else:
        a.out.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','old','new','out'):p.add_argument(k,type=Path)
    p.add_argument('--compare',action='store_true')
    run(p.parse_args())
