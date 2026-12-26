"""Estimate the local implementation opportunity of a fixed program pool.

The oracle uses post-mapping information and is never reported as policy
performance. Input windows come solely from the synthetic development
set. Original graphs, hashes and observables are restored before scoring.
"""
from remap import circuit_costs,code as mapping_code,Path,check,sha,cpu,time,np,resource,os,LIB_HASH,write
from measured import recover,extract
from portfolio import generate,code as generator_code
from rollout import prices,load,torch
from switch_data import batches
from corpus import read
from collections import Counter
import argparse
import json


def code():return sha(Path(__file__).read_bytes()+(generator_code()+mapping_code()).encode())


def alternatives(a):
    root=list(batches(a.source,1190,'dev',a.count))
    check(len(root)==a.count,'insufficient development windows')
    records={key:(seed,*read(body)) for key,seed,kind,body in root}
    check(len(root)==len(records),'duplicate')
    model=None
    identity={}
    if a.policy!='ordered':model,identity=load(a.policy,a.weight)
    tic=cpu()
    requests=[(p,7) for _,p,w in records.values()]
    with torch.inference_mode():
        candidates=generate(requests,model,cap=a.cap,extra=a.extra,quota=a.quota)
    proposals=cpu()-tic
    report=Counter()
    inputs=[]
    for (q,p,w),(group,stats) in zip(records.values(),candidates,strict=True):
        inputs.append((p,[w,*group]))
        report.update(stats)
    charge=prices(inputs)
    jobs=dict(zip(records,zip(inputs,charge,strict=True),strict=True))
    graphs={}
    data={}
    for key,g,view,patch,old in recover(a.source,a.ledger,jobs):
        (p,group),cost=jobs[key]
        check(p==patch.problem and old==group[0],'source integrity')
        impl=[]
        signature=None
        for i,(program,units) in enumerate(zip(group,cost,strict=True)):
            h,observed=extract(g,view,patch,program if i else None)
            if not i:signature=observed
            check(signature==observed,'observable mismatch')
            token='free'
            if h.out:
                token=sha(h.binary())
                graphs.setdefault(token,h)
            impl.append([token,len(program.gates),units,program.gates,program.roots])
        data[key]=[records[key][0],impl]
    check(len(data)==a.count,'incomplete recovery')
    return graphs,data,dict(search_cpu=proposals,resources=dict(report),weights=identity)


def summarize(data,costs):
    total=0.
    summary=Counter()
    result={k:Counter() for k in ('first','small','cheap','aig','shortest_oracle','oracle')}
    for key,(seed,options) in data.items():
        token,d,base,_,_=options[0]
        a,slack,_=costs[token]
        total+=a
        summary['windows']+=1
        summary['alternatives']+=len(options)-1
        summary['unique_changes']+=len({x[0] for x in options})-1
        if len(options)==1:continue
        summary['covered']+=1
        if slack is None or slack<0:
            summary['missing']+=1
            continue
        choices=options[1:]
        def area(r):
            b,s,_=costs[r[0]]
            return b if s is not None and s>=0 else float('inf')
        def aig(r):return sum(1+2*(op==4) for _,_,op in r[3])
        shortest=[r for r in choices if r[1]==choices[0][1]]
        plans=dict(first=choices[0],small=min(shortest,key=lambda r:r[2]),
                   cheap=min(choices,key=lambda r:r[2]),aig=min(choices,key=aig),
                   shortest_oracle=min(shortest,key=area),oracle=min(choices,key=area))
        summary['only_longer']+=int(area(plans['oracle'])<a<=area(plans['shortest_oracle']))
        summary['longer_better']+=int(area(plans['oracle'])<min(a,area(plans['shortest_oracle'])))
        for label,r in plans.items():
            b=area(r)
            result[label].update(win=int(b<a),loss=int(b>a),unchanged=int(r[0]==token),
                                 saved=max(0.,a-b),unverified=int(not np.isfinite(b)))
    for row in result.values():row['fraction']=row['saved']/total
    return dict(totals=dict(summary),reference=total,methods=result)


def main(a):
    check(1<=a.count<=3072 and 1<=a.batch<=128 and sha(Path(os.environ['LIB']).read_bytes())==LIB_HASH,'inputs')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    w=time.monotonic()
    graphs,data,info=alternatives(a)
    print('generated',info,'unique',len(graphs),'cpu',round(cpu()-t,2))
    costs,meta=circuit_costs(a,graphs)
    s=summarize(data,costs)
    print(json.dumps(s))
    params={k:getattr(a,k) for k in ('count','batch','cap','extra','quota','policy')}
    write(a.output,dict(code=code(),config=params,logs=info,cache=meta,data=data,costs=costs,
                        library=LIB_HASH,metrics=s,cpu=cpu()-t,wall=time.monotonic()-w,
                        peak_kib=max(resource.getrusage(i).ru_maxrss for i in (0,-1)),gpu_seconds=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','ledger','cache','output'):p.add_argument(field,type=Path)
    for key,v in dict(count=512,batch=64,cap=240000,extra=1,quota=8).items():
        p.add_argument('--'+key,type=int,default=v)
    p.add_argument('--policy',default='ordered')
    p.add_argument('--weight',type=Path)
    main(p.parse_args())
