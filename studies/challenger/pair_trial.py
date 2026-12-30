"""Counterfactual second choices from the same first measurement.

The complete-panel diagnostic consumes the 32 fit-only exhaustive tables.
The transfer test uses 48 disjoint parents and captures both implementation
and forecast evidence. Every new graph needs a BDD check before mapping.
"""
from pair_policy import (Path,sha,raw,require,torch,np,math,REVISIONS,COMPONENTS,Jurors,
                         suite,load_switch,Revised,reported,recommend,code as policy)
from comparison import (Field,Site,parents,library,outcome,passed,paired,stamp,cpu,
         json,zlib,db_open,resource,time,gc,argparse)
from ballot import cdf
import exhaust
import gzip
import random


FORECASTS=REVISIONS+('average',)+COMPONENTS
CHALLENGERS=('prior','hardware','small','fixed','per_width')
ADAPTIVE=('counter','average','linear','kernel','statistics','policy','joint','blend','ensemble')


def code():return sha(Path(__file__).read_bytes()+(policy()+exhaust.code()).encode())


def hold_apart(book):
    import cohort
    data=cohort.read(book)['parts']['train']
    pool=[(i,r) for i,r in enumerate(data) if 2900<=i<3200]
    rows=[]
    for family in ('pass','borrow','bitclear'):
        available=sorted((r['digest'],i,r) for i,r in pool if r['family']==family)
        rows.extend((i,r) for digest,i,r in available[:16])
    forbidden=[r['tag'] for part,n in (('fit',192),('dev',36),('transfer',99))
                   for i,r in parents(book,part)[:n]]
    tags={r['tag'] for i,r in rows}
    require(len(rows)==len(tags)==48 and tags.isdisjoint(forbidden),'test overlap')
    return sorted(rows)


def check_panel(row,lib,nets,models,tables):
    f=Field(Site.synthetic(row),lib).explore()
    v=Jurors.explore(f,nets)
    learner=Revised(f,v,models)
    ordinary=v.static([])
    for k,ids in exhaust.fixed([h for plan,h in f.history],f.w,tables).items():
        ordinary[k]=[v.keys.index(h) for h in ids]
    require(f.queries==60 and set(ordinary)==set(CHALLENGERS),'baseline panel')
    return f,v,learner,ordinary


def second_choices(learner,v,ordinary,j,values):
    forecasts=learner.forecasts(j,values,FORECASTS)
    obs=reported(values)
    decisions={k:recommend(m,j,obs) for k,m in forecasts.items()}
    for k,ids in ordinary.items():
        decisions[k]=next(t for t in ids if t!=j)
    require(all(t!=j for t in decisions.values()),'repeated submission')
    return forecasts,decisions


def errors(models,targets,values):
    y=np.asarray([reported(v) for v in values])
    scores={}
    for k,f in models.items():
        mean=f.mean[targets]
        sd=f.std[targets]
        error=np.abs(np.exp(mean)/y-1.).mean(0)
        p=cdf((math.log(2.)-mean[:,1])/sd[:,1])
        scores[k]=dict(area_rel=float(error[0]),delay_rel=float(error[1]),
                timing_brier=float(np.mean((p-(y[:,1]<=2.))**2)))
    return scores


def gain(ref,values):
    if not passed(ref):return 0.
    best=min([ref['area']]+[v['area'] for v in values if passed(v)])
    return 100.*(1.-best/ref['area'])


def mean(values):
    return math.fsum(values)/len(values)


def dense_case(row,i,old,lib,nets,models,tables):
    f,v,l,ordinary=check_panel(row,lib,nets,models,tables)
    require(old['parent']==row['digest'] and old['panel']==f.seal() and
              old['metrics'].keys()==f.graph.keys()==old['proof'].keys(),'complete panel mismatch')
    y=[old['metrics'][h] for h in v.keys]
    base=old['metrics'][old['reference']]
    prior=[]
    choices=[]
    diagnostics=[]
    for j,value in enumerate(y):
        pred,picks=second_choices(l,v,ordinary,j,value)
        prior.append(gain(base,[value]))
        choices.append(picks)
        ids=[t for t in v.all if t!=j]
        diagnostics.append(errors(pred,ids,[y[t] for t in ids]))
    methods={}
    for k in choices[0]:
        gain2=[gain(base,[v0,y[q[k]]]) for v0,q in zip(y,choices,strict=True)]
        methods[k]=dict(gain=mean(gain2),second=[p[k] for p in choices])
        if k in diagnostics[0]:
            methods[k]['errors']={metric:mean([e[k][metric] for e in diagnostics]) for metric in diagnostics[0][k]}
    return dict(i=i,parent=row['digest'],panel=old['panel'],keys=v.keys,forecasts=l.signature(),reference=old['reference'],
          oracle=gain(base,y),first=mean(prior),pairs=len(y)*(len(y)-1),methods=methods)


def transfer_case(row,i,previous,lib,nets,models,tables):
    f,v,l,ordinary=check_panel(row,lib,nets,models,tables)
    ref=exhaust.reference(f)
    anchor=v.keys.index(f.prior[1])
    sample=random.Random(int(row['digest'],16)).sample([j for j in v.all if j!=anchor],6)
    calls={}
    proof={}
    def ask(ids):
        keys=sorted({v.keys[j] for j in ids}-calls.keys())
        if not keys:return
        proof.update(f.check(keys))
        if previous:result={h:previous['metrics'][h] for h in keys}
        else:result=outcome({h:f.graph[h] for h in keys})
        require(set(keys)==result.keys() and all('area' in s and len(s['net'])==64 for s in result.values()),
                'incomplete map')
        calls.update(result)
    starts={k:l.start(k) for k in ADAPTIVE}
    ask([anchor]+list(starts.values()))
    value=calls[v.keys[anchor]]
    forecasts,second=second_choices(l,v,ordinary,anchor,value)
    picks={k:[anchor,t] for k,t in second.items()}
    for k,j in starts.items():
        observed=calls[v.keys[j]]
        pred=l.forecasts(j,observed,[k])[k]
        picks['free_'+k]=[j,recommend(pred,j,reported(observed))]
    for k,ids in ordinary.items():picks['free_'+k]=ids[:2]
    ask([j for ids in picks.values() for j in ids]+sample+[v.keys.index(ref)])
    nominated={k:[v.keys[t] for t in ids] for k,ids in picks.items()}
    diagnostic=errors(forecasts,sample,[calls[v.keys[t]] for t in sample])
    methods={}
    for k,ids in nominated.items():
        applied=[calls[h] for h in ids]
        require(len(ids)==2,'over budget')
        methods[k]=dict(gain=gain(calls[ref],applied),timely=any(passed(v) for v in applied),
                   late=sum(not passed(v) for v in applied))
        if k in diagnostic:methods[k]['errors']=diagnostic[k]
    case=dict(i=i,parent=row['digest'],family=row['family'],width=row['width'],panel=f.seal(),
          forecasts=l.signature(),reference=ref,common=v.keys[anchor],audit=[v.keys[t] for t in sample],
          metrics=calls,proof=proof,nominated=nominated,first=gain(calls[ref],[value]),methods=methods)
    if previous:require(raw(previous)==raw(case),'changed transfer result')
    return case


def summarize(rows):
    arms=rows[0]['methods']
    scores={}
    first=mean([r['first'] for r in rows])
    differences={}
    for k in arms:
        results=[r['methods'][k] for r in rows]
        data=np.array([m['gain'] for m in results])
        scores[k]=data
        summary=dict(gain=float(data.mean()),improved=int((data>0).sum()))
        if 'timely' in results[0]:summary.update(timely=sum(m['timely'] for m in results),late=sum(m['late'] for m in results))
        if 'errors' in results[0]:
            summary['errors']={}
            for metric in results[0]['errors']:
                values=np.array([r['errors'][metric] for r in results])
                target=np.array([r['methods']['counter']['errors'][metric] for r in rows])
                summary['errors'][metric]=dict(mean=float(values.mean()),loss_reduction=paired(values,target))
        differences[k]=summary
    for k,data in scores.items():
        differences[k]['counter_minus_this']=paired(scores['counter'],data)
        if 'free_counter' in scores:
            differences[k]['free_counter_minus_this']=paired(scores['free_counter'],data)
    summary=dict(parents=len(rows),first=first,methods=differences)
    if 'oracle' in rows[0]:
        summary.update(oracle=mean([r['oracle'] for r in rows]),pairs=sum(r['pairs'] for r in rows))
    else:
        summary.update(measured=sum(len(r['metrics']) for r in rows),
            timely_reference=sum(passed(r['metrics'][r['reference']]) for r in rows),
            late=sum(not passed(v) for r in rows for v in r['metrics'].values()))
    return summary


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    wall=time.monotonic()
    nets,weights=suite(a.weights)
    models,extra=load_switch(a.models,weights)
    opts=dict(nets=nets,lib=library(),models=models,tables=exhaust.read_tables(a.fixed))
    dense=a.study=='dense'
    if dense:
        rows=parents(a.book,'fit')[160:192]
        db=db_open(a.database)
        labels=[json.loads(zlib.decompress(x)) for x, in db.execute('select item from records order by idx')]
        db.close()
        require(len(rows)==len(labels),'incomplete dense set')
    elif a.study=='smoke':rows=parents(a.book,'dev')[36:37]
    else:rows=hold_apart(a.book)
    config=dict(study=a.study,engine=code(),frozen=weights,models=extra,parents=sha(raw(rows)),
          sample=[i for i,r in rows],tech=stamp(),fixed=sha(a.fixed.read_bytes()))
    if a.replay:
        doc=json.loads(gzip.decompress(a.replay.read_bytes()))
        require(raw(doc['config'])==raw(config) and len(rows)==len(doc['records']),'replay population')
    else:a.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for j,(i,row) in enumerate(rows):
        file=a.out/(str(i)+'.json.gz')
        if dense:
            result=dense_case(row,i,labels[j],**opts)
        elif a.replay:
            result=transfer_case(row,i,doc['records'][j],**opts)
        elif file.exists():
            prev=json.loads(gzip.decompress(file.read_bytes()))
            require(raw(prev['config'])==raw(config) and prev['record']['parent']==row['digest'],'stale row')
            result=prev['record']
        else:
            result=transfer_case(row,i,None,**opts)
            tmp=file.with_suffix('.partial')
            tmp.write_bytes(gzip.compress(raw(dict(config=config,record=result)),mtime=0))
            tmp.replace(file)
        results.append(result)
        print(i,row['family'],row['width'],len(results),len(result.get('metrics',{})),
              round(cpu()-t,2),round(time.monotonic()-wall,2),resource.getrusage(0).ru_maxrss,flush=True)
        gc.collect()
    summary=summarize(results)
    output=raw(dict(config=config,records=results,summary=summary))
    if a.replay:require(raw(doc)==output,'replay mismatch')
    else:(a.out/('paired-'+a.study+'.json.gz')).write_bytes(gzip.compress(output,mtime=0))
    print('paired',sha(output),'first',summary['first'],flush=True)
    for k,v in sorted(summary['methods'].items(),key=lambda x:-x[1]['gain']):
        print(k,round(v['gain'],5),v['counter_minus_this'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=('dense','transfer','smoke'))
    for k in ('book','weights','models','fixed','out'):p.add_argument(k,type=Path)
    p.add_argument('--database',type=Path)
    p.add_argument('--replay',type=Path)
    run(p.parse_args())

