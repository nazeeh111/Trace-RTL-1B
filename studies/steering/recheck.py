"""Recompute paired validation effects and optionally reproduce every plan."""
from discover import (scores,restore,read,raw,check,sha,file_sha,table,emit,verify,
                      Path,torch,options,argparse,Counter,cpu,execute,version)
from train_simulator import records,validate,open_sequence
from tablegen import write
from shifter import test as shifter
import numpy as np

BASE=Path(__file__).resolve().parent/'results'


def values(row,key):
    impl=row['impl']
    base,slack,_=impl['fixed-0']['mapped']
    check(base>0 and slack>=0,'invalid common reference')
    v,s,h=impl[key+'-0']['mapped']
    check(np.isfinite([v,s]).all() and v>0 and len(h)==64,'unmeasured result')
    return base,min(base,v) if s>=0 else base


def stats(rows,key,other):
    delta=[]
    groups={}
    won=lost=passed=0
    for row in rows:
        base,x=values(row,key)
        _,y=values(row,other)
        won+=x<y
        lost+=x>y
        ups=row['paths'][key][0]['increases']
        passed+=int(x<y and ups>0)
        delta.append([(y-x)/base,1-x/y])
        groups.setdefault(row['record']['family'],[]).append(delta[-1])
    a=np.asarray(delta)
    boot=np.random.default_rng(496).integers(len(rows),size=(10000,len(rows)))
    return dict(wins=won,losses=lost,ties=len(rows)-won-lost,via_increase=passed,
                difference=a.mean(0).tolist(),interval=np.percentile(a[boot].mean(1),[2.5,97.5],axis=0).tolist(),
                families={k:dict(count=len(v),delta=np.mean(v,axis=0).tolist()) for k,v in groups.items()})


def models():
    names=('check graph28 unary28 mask28 null28 tunearea28 tuneprice28 tuneshuffle28 '
           'rollcost29 rolldag29 rollstatic29 rollprice29 rollsham29 rollblind29 rollcheck29')
    for tag in names.split():
        d=BASE/tag
        report=read(d/'report.json')
        for k in ('initial','best','int8','final'):
            check(report[k]==file_sha(d/(k+'.safetensors')),'different weights '+tag)
        if tag.startswith('roll'):yield tag,d,report


def compare(part,tag,n,book,a):
    data=read(BASE/(part+'.json.gz'))
    rows=data['rows']
    saved=data['summary']
    spec=saved['spec']
    model,meta=restore(BASE/tag/'int8.safetensors')
    check(len(rows)==n and spec['planner']==version() and spec['split']=='selection' and
          spec['models']['model']==
          file_sha(BASE/tag/'int8.safetensors'),'validation configuration')
    check(spec['budget']==dict(beam=2,probes=3,take=1),'budget')
    baseline=set(rows[0]['cost'])
    check(baseline==set('fixed sample axis lift greedy analytic_free analytic_monotone model_free model_monotone model_shuffle'.split()),'roster')
    tally=Counter()
    for j,row in enumerate(rows):
        rec=row['record']
        check(rec==book['parts']['selection'][j] and set(row['cost'])==baseline,'population')
        check(set(row['impl'])=={k+'-0' for k in baseline},'external trials')
        t=table(rec)
        plans={key:q['plan'] for key,q in row['impl'].items()}
        if a.replan:
            trial,cost,paths=options(t,{'model':model},spec['budget'])
            check(raw(plans)==raw(trial) and raw(paths)==raw(row['paths']),'policy replay')
        if a.remap:
            results=execute(t,plans)
            check(raw(results['impl'])==raw(row['impl']),'remap mismatch')
        for key,v in row['impl'].items():
            g=verify(t,emit(t,v['plan']))
            check(sha(g.binary())==v['graph'] and g.score()==(v['size'],v['depth']),'plan changed')
            values(row,key[:-2])
            tally.update(verified=1)
        for key,records_ in row['paths'].items():
            p=records_[0]
            check(len(records_)==1 and p['plan']==plans[key+'-0'] and p['graph']==row['impl'][key+'-0']['graph'],
                  'selected proposal')
            path=p['transient']
            check(len(path)==len(p['plan'])+1 and p['estimate']==path[-1] and
                  p['increases']==sum(b>c for c,b in zip(path,path[1:])),'invalid transient')
        tally.update(compiled=row['compile_cpu'],mapper=row['map_cpu'],unique=row['mapped'])
    totals=scores(rows,1)
    check(totals==saved['first']==saved['search'],'score changed')
    pairs={k:stats(rows,'model_free',k) for k in sorted(baseline-{'model_free'})}
    print(part,dict(tally),flush=True)
    for k in ('model_monotone','lift','analytic_free'):
        z=pairs[k]
        print(k,z['wins'],z['losses'],z['via_increase'],z['difference'],z['interval'])
    return dict(contrast=pairs,observed=dict(tally),totals=totals,settings=spec)


def run(a):
    torch.set_num_threads(1)
    shifter()
    book=read(BASE/'manifest.json.gz')
    programs=list(models())
    for tag,folder,report in programs:
        full,info=restore(folder/'best.safetensors')
        check(info['training']['spec']==report['config'],'model description')
    summary=dict(early=compare('early','rollcheck29',48,book,a),
                 full=compare('search','rollcost29',140,book,a))
    file=BASE/'paired.json'
    if a.write:
        check(not file.exists(),'published summary exists')
        write(file,summary)
    else:check(raw(read(file))==raw(summary),'changed paired report')
    if a.db:
        db,spec=open_sequence(a.db,book)
        dev,settings=records(book,db,'selection',140)
        for tag,d,r in programs:
            check(r['config']['dev']==settings and r['config']['teacher']==spec,'different labels')
            reference=read(d/'predictions.json.gz')
            for k,name in [('best','selected'),('int8','quantized')]:
                net,meta=restore(d/(k+'.safetensors'))
                head='full' if k=='best' else 'quantized'
                v,rows=validate(net,dev,1,True)
                check(v==r[name] and rows==reference[head],'different predictions '+tag)
            print(tag,v['optimal'],v['mean_regret'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path)
    for k in ('write','replan','remap'):p.add_argument('--'+k,action='store_true')
    run(p.parse_args())
