"""Separate effects on generation and selection by crossing four policies.

A guide synthesizes 60 complete AIGs in five rounds after a shared seed
population. A selector picks three implementations from this population,
receiving only its own prior reports. Each pair gets the same budget.
The guide and selector can use different predictors. This is a secondary
study on the preselected RTL replay subset, with the primary study frozen.
"""
from variation import (Evolution,sha,raw,require,np,torch,Path,code as propose)
from comparison import (parents,Site,library,cpu,time,stamp,advisors,reported,outcome,
    aggregate,paired,show,benefits,argparse,json,gc,resource,Counter)
from rtl_replay import select,code as subset
import gzip
import itertools


ARMS=('joint','linear','blend','scramble')
TARGET='joint/joint'
SEED=29611


def code():return sha(Path(__file__).read_bytes()+(propose()+subset()).encode())


def models(folder):
    inputs=[]
    for name in ('joint','scramble'):
        for seed in (5171,6513,3571):
            inputs.append((name,folder/(name+'-'+str(seed)+'.safetensors')))
    inputs.append(('linear',folder/'linear.safetensors'))
    return advisors(inputs)


def generate(site,lib,nets):
    fields={}
    voters={}
    heads={}
    for guide in ARMS:
        f=Evolution(site,lib).evolve(guide,nets,seed=SEED)
        r=f.observe(nets)
        fields[guide],voters[guide]=f,r
        heads[guide]=dict(history=f.history,ancestors=f.generation,panel=f.seal(),
            forecast=r.signature(),queries=f.queries,unique=len(f.graph))
    require(len({sha(raw(f.history[:20])) for f in fields.values()})==1,'different seeds')
    require(all(f.queries==60 and len(f.history)==60 for f in fields.values()),'proposal budget')
    return fields,voters,heads


def case(i,row,lib,nets,previous=None):
    fields,voters,heads=generate(Site.synthetic(row),lib,nets)
    ref=fields['joint'].history[3][1]
    require(fields['joint'].history[3][0]==dict(cell='static',tree='bk'),'reference')
    guide_for={guide+'/'+selector:(guide,selector) for guide,selector in itertools.product(ARMS,repeat=2)}
    past={name:[] for name in guide_for}
    nominations={name:[] for name in guide_for}
    metrics={}
    proof={}
    plans={}
    def observe(order):
        lookup={}
        for guide,h in order:
            if h in proof:continue
            lookup.setdefault(h,guide)
        if not lookup:return
        pool={}
        for guide in ARMS:
            requested=sorted(h for h,m in lookup.items() if m==guide)
            if not requested:continue
            f=fields[guide]
            proof.update(f.check(requested))
            for h in requested:
                g=f.graph[h]
                require(sha(g.binary())==h,'program changed')
                plans[h]=f.plan[h]
                pool[h]=g
        if previous:
            new={h:previous['metrics'][h] for h in pool}
        else:new=outcome(pool)
        require(new.keys()==pool.keys() and all(v['area']>0 and len(v['net'])==64 for v in new.values()),
                'incomplete implementation')
        metrics.update(new)
    for slot in range(3):
        active={}
        for name,(guide,selector) in guide_for.items():
            r=voters[guide]
            j,_=r.pred[selector].choose(r.kernel,past[name],r.all)
            active[name]=(guide,j,r.keys[j])
        observe((guide,h) for guide,j,h in active.values())
        for name,(guide,j,h) in active.items():
            nominations[name].append(h)
            past[name].append((j,reported(metrics[h])))
    observe([('joint',ref)])
    require(all(len(set(v))==3 for v in nominations.values()) and metrics.keys()==proof.keys(),'reports')
    result=dict(i=i,parent=row['digest'],family=row['family'],width=row['width'],reference=ref,
        panels=heads,nominated=nominations,metrics=metrics,proof=proof,plans=plans)
    if previous:require(raw(previous)==raw(result),'changed measured trajectory')
    return result


def effects(rows):
    values=[benefits(r)[0] for r in rows]
    def column(guide,selector):return np.array([v[guide+'/'+selector] for v in values])
    output={}
    for context in ARMS:
        for alternative in ARMS[1:]:
            left=column('joint',context)
            right=column(alternative,context)
            output['change_guide/'+context+'/'+alternative]=paired(left,right)
            left=column(context,'joint')
            right=column(context,alternative)
            output['change_selector/'+context+'/'+alternative]=paired(left,right)
    return output


def run(a):
    t=cpu()
    wall=time.monotonic()
    rows=(select(a.book,8) if not a.smoke else parents(a.book,'dev')[36:37])
    nets,weights=models(a.weights)
    lib=library()
    config=dict(engine=code(),tech=stamp(),seed=SEED,weights=weights,parents=sha(raw(rows)),
             sample=[i for i,r in rows],arms=ARMS,target=TARGET,smoke=a.smoke)
    values=[]
    if a.replay:
        doc=json.loads(gzip.decompress(a.replay.read_bytes()))
        require(raw(doc['config'])==raw(config) and len(doc['records'])==len(rows),'wrong replay')
    else:a.out.mkdir(parents=True,exist_ok=True)
    for pos,(i,r) in enumerate(rows):
        file=a.out/(str(i)+'.json.gz')
        if a.replay:
            item=case(i,r,lib,nets,doc['records'][pos])
        elif file.exists():
            prev=json.loads(gzip.decompress(file.read_bytes()))
            require(raw(prev['config'])==raw(config) and prev['record']['parent']==r['digest'],'other trial')
            item=prev['record']
        else:
            item=case(i,r,lib,nets)
            record=gzip.compress(raw(dict(config=config,record=item)),mtime=0)
            tmp=file.with_suffix('.partial')
            tmp.write_bytes(record)
            tmp.replace(file)
        values.append(item)
        print(i,r['family'],r['width'],len(values),len(item['metrics']),round(cpu()-t,2),
              round(time.monotonic()-wall,2),resource.getrusage(0).ru_maxrss,flush=True)
        gc.collect()
    stats=show(values,TARGET)
    stats['effects']=effects(values)
    results=dict(config=config,records=values,summary=stats)
    if a.replay:require(raw(results)==raw(doc),'changed analysis')
    else:(a.out/'crossed.json.gz').write_bytes(gzip.compress(raw(results),mtime=0))
    print('crossed',sha(raw(results)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','weights','out'):p.add_argument(k,type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--replay',type=Path)
    torch.set_num_threads(1)
    run(p.parse_args())

