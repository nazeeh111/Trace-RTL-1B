"""Map each proposal inside its original cone of observable outputs.

Read development records only. Restore every source window, replay tuple
constraints and compare *all* output bits on all local input assignments.
Every unique resulting AIG receives a separate ABC network and CEC query.
Delay is a local max-delay estimate. No full-design acceptance occurs here.
"""
from rollout import write,code as rollout_code,Path,check,sha,np
from measured import build,cpu,LIB_HASH,version,ROOT
from collections import Counter,defaultdict
import sys
import os
import resource
import sqlite3
import json
import time
import argparse
sys.path.insert(0,str(ROOT/'order'))
from map_cost import stamp,measured


def code():
    return sha(b''.join(k.read_bytes() for k in (Path(__file__),ROOT/'relation/measured.py'))+
               (rollout_code()+version()+stamp()+LIB_HASH).encode())


def load(a):
    seen={}
    keys=None
    sources={}
    estimate=defaultdict(dict)
    for item in a.runs:
        name,path=item.split('=',1)
        check(name.isalnum() and name not in sources and name!='source','method id')
        path=Path(path)
        report=json.loads((path/'report.json').read_text())
        cfg=report['config']
        check(cfg['code']==rollout_code() and set(a.beams)<=set(cfg['beams']),'policy version or beam')
        signature=sha(json.dumps(cfg,sort_keys=True).encode())
        samples=[]
        for part in sorted(path.glob('[0-9][0-9][0-9][0-9][0-9].json')):
            record=json.loads(part.read_text())
            check(record['id']==signature and int(part.stem)==len(samples),'mismatched results')
            samples.extend(record['records'])
        ids=[e['tag'] for e in samples]
        check(len(ids)==len(set(ids))==report['metrics']['roots']['total'],'incomplete measurements')
        if keys is None:keys=ids
        check(keys==ids,'different workloads')
        sources[name]=dict(config=cfg,metrics=report['metrics'])
        for task in samples:
            tag=task['tag']
            group=seen.setdefault(tag,{})
            estimate[tag]['source']=task['base']
            for beam in a.beams:
                result=task['rollouts'][str(beam)]
                k=name+'-'+str(beam)
                group[k]=(result['gates'],result['roots']) if result['solutions'] else None
                estimate[tag][k]=result['cheapest']
    with sqlite3.connect(f'file:{a.source}?mode=ro',uri=True) as db:
        rows=db.execute("select id,seed from examples where fold='dev' and seed<1190 order by id limit ?",
                        (len(keys),)).fetchall()
        check([k for k,_ in rows]==keys and len(keys)<=3072,'development only')
        seeds=dict(rows)
    return sources,seen,estimate,seeds


def circuit_costs(a,graphs):
    db=sqlite3.connect(a.cache,timeout=90)
    db.executescript('''
        create table if not exists meta(k text);
        create table if not exists jobs(i integer primary key,input text,cpu real,wall real);
        create table if not exists costs(k text primary key,result text,digest text,job int);
    ''')
    key=sha((version()+stamp()+LIB_HASH).encode())
    if not db.execute('select * from meta').fetchall():
        with db:db.execute('insert into meta values(?)',(key,))
    check(db.execute('select * from meta').fetchall()==[(key,)],'incompatible mapper')
    result={'free':[0.,None,'free']}
    missing=[]
    for k in sorted(graphs):
        rec=db.execute('select result,digest from costs where k=?',(k,)).fetchone()
        if rec:
            check(rec[1]==sha((k+rec[0]).encode()),'cache integrity')
            result[k]=json.loads(rec[0])
        else:missing.append(k)
    print('cache',len(graphs),len(missing))
    for i in range(0,len(missing),a.batch):
        group=missing[i:i+a.batch]
        tic=cpu()
        start=time.monotonic()
        values=measured([graphs[k] for k in group])
        tick=cpu()-tic
        wall=time.monotonic()-start
        with db:
            job=db.execute('insert into jobs(input,cpu,wall) values(?,?,?)',
                           (sha(''.join(group).encode()),tick,wall)).lastrowid
            for k,v in zip(group,values,strict=True):
                raw=json.dumps(v,allow_nan=False)
                db.execute('insert into costs values(?,?,?,?)',(k,raw,sha((k+raw).encode()),job))
                result[k]=v
        if not i%(10*a.batch):print('mapped',i+len(group),round(tick,2),round(wall,2))
    costs=db.execute('select count(*),sum(cpu),sum(wall) from jobs').fetchone()
    db.close()
    return result,dict(new=len(missing),unique=len(graphs),jobs=costs[0],ledger_cpu=costs[1],ledger_wall=costs[2])


def results(rows,seeds,costs,estimate):
    parents=sorted(set(seeds.values()))
    methods=sorted(next(iter(rows.values())))
    methods.remove('source')
    saved=np.zeros((len(parents),1+len(methods)))
    summary={k:Counter() for k in methods}
    details=[]
    for key,choices in sorted(rows.items()):
        ref=choices['source']
        area,slack,_=costs[ref]
        index=parents.index(seeds[key])
        saved[index,0]+=area
        details.append(dict(key=key,seed=seeds[key],ids=choices,estimate=estimate[key]))
        for col,method in enumerate(methods,1):
            k=choices[method]
            new,delay,_=costs[k]
            eligible=slack is not None and delay is not None and min(slack,delay)>=0
            claimed=estimate[key][method]
            expects=claimed is not None and claimed<estimate[key]['source']
            saved[index,col]+=max(0,area-new) if eligible else 0
            summary[method].update(raw=area-new,win=int(eligible and new<area),loss=int(new>area),
                    unchanged=int(k==ref),unverified=int(not eligible),predicted=int(expects),
                    predicted_win=int(expects and eligible and new<area),
                    predicted_loss=int(expects and new>area),
                    missed_win=int(not expects and eligible and new<area))
    rng=np.random.default_rng(416)
    draws=rng.multinomial(len(parents),np.full(len(parents),1/len(parents)),size=20000)
    samples=draws@saved
    check(float(samples[:,0].min())>0,'empty cost')
    fractions=samples[:,1:]/samples[:,[0]]
    point=saved[:,1:].sum(0)/saved[:,0].sum()
    def interval(x):return np.percentile(x,[2.5,97.5]).tolist()
    measurements={}
    for i,k in enumerate(methods):
        measurements[k]=dict(**summary[k],fraction=float(point[i]),interval=interval(fractions[:,i]),
             contrasts={q:dict(delta=float(point[i]-point[j]),interval=interval(fractions[:,i]-fractions[:,j]))
                        for j,q in enumerate(methods) if q!=k})
    return dict(n=len(rows),parents=len(parents),bootstrap=20000,seed=416,reference=float(saved[:,0].sum()),
                results=measurements,records=details,implementations=costs)


def run(a):
    check(1<=a.batch<=128 and a.beams and len(set(a.beams))==len(a.beams),'batch or beams')
    check(sha(Path(os.environ['LIB']).read_bytes())==LIB_HASH,'technology')
    t=cpu();w=time.monotonic()
    sources,requests,estimate,seeds=load(a)
    rows,graphs=build(a,requests)
    check(set(rows)==set(requests),'lost windows')
    print('reconstructed',len(rows),len(graphs),round(cpu()-t,2))
    costs,log=circuit_costs(a,graphs)
    report=results(rows,seeds,costs,estimate)
    for method,v in report['results'].items():
        print(method,v['win'],v['loss'],v['predicted'],v['predicted_win'],round(v['fraction']*100,5))
    report.update(sources=sources,code=code(),library=LIB_HASH,cache=log,batch=a.batch,cpu=cpu()-t,
        wall=time.monotonic()-w,peak_kib=max(resource.getrusage(i).ru_maxrss for i in (0,-1)),gpu_seconds=0)
    write(a.output,report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','ledger','cache','output'):p.add_argument(field,type=Path)
    p.add_argument('runs',nargs='+',metavar='ID=RUN')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--beams',type=int,nargs='+',default=[1,4])
    run(p.parse_args())
