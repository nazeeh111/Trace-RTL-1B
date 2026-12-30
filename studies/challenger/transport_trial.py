"""Generate carry/readout programs under a strict complete-graph budget.

Each guide constructs its own population from the same 20 ancestors. A
different selector may then choose implementations. Post-decision twins
retain each selected program and command assignment, disabling only state
transport. These measurements never enter any decision.
"""
from state_transport import Builder,Choice,states,witness,code as construction
from cohort import TRANSFER,Field,Site,Path,sha,raw,require,read,parents,library,CAP
from comparison import (Jurors,advisors,reported,outcome,passed,aggregate,paired,show,benefits,exhaust,
     cpu,time,stamp,np,torch,argparse,json,gc,resource,Counter,code as decision)
from ballot import feature
import gzip
from itertools import product

GUIDES=('joint','kernel','blend','scramble')
EXTRA=('policy','linear','aig','cover')
TARGET='joint/joint'
SEEDS=(0,1,2,3,5,6,9,20,21,23,24,26,27,29,30,31,32,33,35,38)
SAMPLE=8


def code():return sha(Path(__file__).read_bytes()+(construction()+decision()).encode())


def models(folder):
    inputs=[]
    for name in ('joint','scramble','policy'):
        for seed in (5171,6513,3571):
            inputs.append((name,folder/(name+'-'+str(seed)+'.safetensors')))
    for name in ('kernel','linear','aig'):
        inputs.append((name,folder/(name+'.safetensors')))
    return advisors(inputs)


def select(bank):
    rows=read(bank)['parts']['train']
    sample=[]
    for family in TRANSFER:
        group=sorted((rows[i]['digest'],i) for i in range(2600,2900) if rows[i]['family']==family)
        require(len(group)>=SAMPLE,'small group')
        sample.extend((i,rows[i]) for digest,i in group[:SAMPLE])
    return sorted(sample)


def score(f,nets,cache):
    order=list(f.graph)
    for h in order:
        if h not in cache:cache[h]=feature(f.graph[h])
    return Jurors(nets,np.stack([cache[h] for h in order]),order,f.plan,f.prior)


def rank(f,nets,cache,guide,lo,hi,limit):
    """Rank parent implementations by predicted area improvement under timing."""
    v=score(f,{guide:nets[guide]} if guide in nets else {},cache)
    prediction=v.pred[guide]
    gain,p=prediction.improvement([],False)
    def key(i):
        j=v.keys.index(f.history[i][1])
        return -round(gain[j],10),-p[j],prediction.mean[j,0],i
    slots=sorted((j for j in range(lo,hi) if not isinstance(f.history[j][0]['cell'],str)),key=key)
    selected=[]
    used=Counter()
    for j in slots:
        plan,h=f.history[j]
        if h in {f.history[k][1] for k in selected}:continue
        if used[plan['cell']]>=limit:continue
        selected.append(j)
        used[plan['cell']]+=1
        if len(selected)==4:break
    require(len(selected)==4,'insufficient parent diversity')
    return selected


def guide_panel(original,lib,nets,cache,guide):
    f=Builder(original.site,lib)
    full=(1<<f.w)-1
    for k in SEEDS:
        plan,h=original.history[k]
        require(f.put(plan)==h,'ancestor changed')
    require(len(f.history)==20,'seed count')
    lineage=list(SEEDS)
    def child(index,**constraints):
        plan=f.history[index][0]
        f.put(dict(plan,**constraints))
        lineage.append(index)
    for i in rank(f,nets,cache,guide,0,20,1):
        logic,initial,close=states(f.site.values,Choice(*f.history[i][0]['cell']))
        for assignment,style in ((close,0),(close,4),(0,4),(logic,4)):
            child(i,commands=assignment,protected=full,fused=style)
    require(len(f.history)==36,'assignment count')
    early=(1<<(2*f.w//3))-1
    late=full^((1<<(f.w//2))-1)
    split=(full^early)|((1<<(f.w//3))-1)
    for i in rank(f,nets,cache,guide,20,36,2):
        style=f.history[i][0]['fused']
        for bits,extra in ((late,0),(early,1),(split,0),(full,2)):
            child(i,protected=bits,fused=style^extra)
    require(len(f.history)==52,'position count')
    for i in rank(f,nets,cache,guide,20,52,2):
        plan=f.history[i][0]
        q=Choice(*plan['cell'])
        logic,initial,close=states(f.site.values,q)
        # Toggle the first eligible truth-table class with maximum mismatch.
        classes={}
        for j,t in enumerate(f.site.values):
            if logic&(1<<j):classes[t.emit]=classes.get(t.emit,0)|(1<<j)
        assigned=plan['commands']
        flip=min(classes.values(),key=lambda m:(-((assigned^close)&m).bit_count(),m),default=0)
        child(i,commands=assigned^flip,fused=plan['fused']^4)
        # Increase (or shrink) the active boundary by one bit on each side.
        bits=plan['protected']
        next_bits=(bits|(bits<<1)|(bits>>1))&full if bits!=full else full^((1<<(f.w//4))-1)
        child(i,protected=next_bits,fused=plan['fused']^1)
    require(len(f.history)==len(lineage)==CAP,'budget')
    return f,lineage


def trial(i,row,lib,nets,tables,old=None):
    site=Site.synthetic(row)
    original=Field(site,lib).explore()
    ref=original.history[9][1]
    require(original.history[9][0]==dict(cell='static',tree='bk'),'reference')
    cache={}
    panels={'original':original}
    voter={'original':score(original,nets,cache)}
    lineage={'original':list(range(CAP))}
    common={k:nets[k] for k in GUIDES if k in nets}
    for guide in GUIDES:
        f,link=guide_panel(original,lib,nets,cache,guide)
        panels[guide]=f
        lineage[guide]=link
        voter[guide]=score(f,common,cache)
    require(len({sha(raw(panels[k].history[:20])) for k in GUIDES})==1,'different ancestors')
    summaries={k:dict(history=f.history,lineage=lineage[k],unique=len(f.graph),forecast=voter[k].signature(),
                 seal=f.seal(),queries=f.queries) for k,f in panels.items()}
    def active_slots(f):
        return [j for j,h in enumerate(f.graph) if f.plan[h].get('protected')]
    assignments={}
    for guide,style in product(panels,GUIDES):
        assignments[guide+'/'+style]=(guide,style,voter[guide].all)
    for style in EXTRA:
        assignments['original/'+style]=('original',style,voter['original'].all)
    for guide in GUIDES:
        assignments[guide+'/restricted']=(guide,'joint',active_slots(panels[guide]))
    fixed=exhaust.fixed([h for plan,h in original.history],site.w,tables)
    fixed['prior']=original.prior
    fixed['hardware']=sorted(original.graph,key=lambda h:original.graph[h].score()[0])[:3]
    picks={'original/'+k:list(v) for k,v in fixed.items()}
    plans={}
    past={}
    rankings={}
    proof={}
    measures={}
    for name in assignments:
        picks[name]=[]
        past[name]=[]
        rankings[name]=[]
    def observe(order):
        pool={}
        for k,g in panels.items():
            requested=sorted({h for guide,h in order if guide==k and h not in proof})
            if not requested:continue
            proof.update(g.check(requested))
            for h in requested:
                obj=g.graph[h]
                require(sha(obj.binary())==h,'changed implementation')
                pool[h]=obj
                plans[h]=g.plan[h]
        if not pool:return
        values=outcome(pool) if old is None else {h:old['metrics'][h] for h in pool}
        require(values.keys()==pool.keys() and all(v['area']>0 and len(v['net'])==64 for v in values.values()),
                'incomplete map')
        measures.update(values)
    for j in range(3):
        active={}
        for name,(guide,style,allowed) in assignments.items():
            v=voter[guide]
            idx,estimate=v.pred[style].choose(v.kernel,past[name],allowed)
            active[name]=(guide,idx,v.keys[idx])
            rankings[name].append(estimate)
        observe([(k,h) for k,idx,h in active.values()])
        for name,(k,idx,h) in active.items():
            picks[name].append(h)
            past[name].append((idx,reported(measures[h])))
    observe([('original',ref)]+[('original',h) for ids in fixed.values() for h in ids])
    decision_maps=len(measures)
    # Counterfactuals spend no policy budget and are never used by a policy.
    counter=panels['twin']=Builder(site,lib)
    pairs={}
    for style in ('joint','restricted'):
        key='joint/'+style
        dst='twin/'+style
        details=[]
        for h in picks[key]:
            plan=panels['joint'].plan[h]
            if not plan.get('protected'):other=h
            else:other=counter.put(dict(plan,protected=0))
            details.append((h,other))
        pairs[key]=details
        picks[dst]=[b for a,b in details]
    observe([('twin',h) for h in counter.graph])
    require(all(len(set(v))==3 for k,v in picks.items() if not k.startswith('twin/')),'repeated submission')
    require(set(measures)==proof.keys()==plans.keys(),'measurement coverage')
    data=dict(i=i,parent=row['digest'],family=row['family'],width=row['width'],panels=summaries,rankings=rankings,
           reference=ref,nominated=picks,metrics=measures,proof=proof,plans=plans,twins=pairs,decision_maps=decision_maps)
    if old is not None:require(raw(old)==raw(data),'changed generated program')
    return data


def effects(rows):
    results=[benefits(r) for r in rows]
    def col(k):return np.array([scores[k] for scores,winners in results])
    report={}
    for style in ('joint','restricted'):
        k='joint/'+style
        report[k+'/disable_state']=paired(col(k),col('twin/'+style))
        for other in GUIDES[1:]:
            report[k+'/other_guide/'+other]=paired(col(k),col(other+'/'+style))
    for style in GUIDES[1:]:
        report[TARGET+'/other_selector/'+style]=paired(col(TARGET),col('joint/'+style))
    detail={}
    for key in rows[0]['nominated']:
        guide=key.split('/')[0]
        if guide not in GUIDES:continue
        changed=timely=wins=0
        for row,(scores,winners) in zip(rows,results,strict=True):
            seed={h for plan,h in row['panels'][guide]['history'][:20]}
            moved=[h for h in row['nominated'][key] if h not in seed]
            changed+=len(moved)
            timely+=sum(passed(row['metrics'][h]) for h in moved)
            wins+=int(winners[key] in moved and scores[key]>0)
        detail[key]=dict(selected=changed,timely=timely,improved_by_generated=wins)
    return dict(changes=report,use=detail,decision_maps=sum(row['decision_maps'] for row in rows),
                twin_maps=sum(len(row['metrics'])-row['decision_maps'] for row in rows))


def run(a):
    t=cpu()
    wall=time.monotonic()
    witness()
    rows=parents(a.book,'dev')[37:38] if a.smoke else select(a.book)
    lib=library()
    nets,weights=models(a.weights)
    config=dict(engine=code(),tech=stamp(),weights=weights,smoke=a.smoke,parents=sha(raw(rows)),
                fixed=sha(a.fixed.read_bytes()),sample=[i for i,r in rows],seed_slots=SEEDS,guides=GUIDES,target=TARGET)
    if a.replay:
        doc=json.loads(gzip.decompress(a.replay.read_bytes()))
        require(raw(doc['config'])==raw(config) and len(doc['records'])==len(rows),'changed replay')
    else:a.out.mkdir(parents=True,exist_ok=True)
    tables=exhaust.read_tables(a.fixed)
    records=[]
    for pos,(i,row) in enumerate(rows):
        file=a.out/(str(i)+'.json.gz')
        if a.replay:
            data=trial(i,row,lib,nets,tables,doc['records'][pos])
        elif file.is_file():
            previous=json.loads(gzip.decompress(file.read_bytes()))
            require(raw(previous['config'])==raw(config) and previous['record']['parent']==row['digest'],
                    'changed protocol')
            data=previous['record']
        else:
            data=trial(i,row,lib,nets,tables)
            tmp=file.with_suffix('.partial')
            tmp.write_bytes(gzip.compress(raw(dict(config=config,record=data)),mtime=0))
            tmp.replace(file)
        records.append(data)
        print(i,row['family'],row['width'],len(records),len(data['metrics']),round(cpu()-t,2),
              round(time.monotonic()-wall,2),resource.getrusage(0).ru_maxrss,flush=True)
        gc.collect()
    stats=show(records,TARGET)
    stats['effects']=effects(records)
    summary=dict(config=config,records=records,summary=stats)
    if a.replay:require(raw(summary)==raw(doc),'changed frozen decisions or diagnostics')
    else:(a.out/'transport.json.gz').write_bytes(gzip.compress(raw(summary),mtime=0))
    print('transport',sha(raw(summary)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','weights','fixed','out'):p.add_argument(key,type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--replay',type=Path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(p.parse_args())

