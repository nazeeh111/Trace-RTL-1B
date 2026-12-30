"""Sensitivity of the *same mapped circuits* to a different delay limit.

This post-hoc diagnostic reuses the 32 dense development panels. It does
not resynthesize designs, estimate a new clocked implementation, or change
the 2 ns primary endpoint. Credit is 100 times the ratio of the smallest
feasible area on the full panel to the best feasible submitted area. Misses,
including impossible deadlines, score zero. Every fixed policy is refit
without the evaluated parent, separately for each limit and slot budget.
"""
from comparison import (Path,argparse,parents,raw,sha,require,db_open,json,zlib,Field,
        Site,Jurors,library,torch,advisors,paired,cpu,gc,np,stamp,exhaust)
from ballot import reported
from dataclasses import replace
from itertools import combinations
from functools import lru_cache
import math
import gzip


LIMITS=(.8,1.,1.2,1.4,1.6,1.8,2.,2.2,2.4,2.8,3.2)
METHODS=('joint','kernel','linear','policy','aig','scramble','size','cover','blend')


def credit(calls,limit):
    min_area=min((a for a,d in calls if d<=limit),default=0.)
    return [100.*min_area/a if d<=limit else 0. for a,d in calls]


@lru_cache(2)
def subsets(n):return np.array(list(combinations(range(60),n)))


def fit(records,limit,budget):
    """Optimize all 60 choices or all 34,220 triples. Exclude the evaluated row."""
    width=np.array([r['width'] for r in records])
    choices=subsets(budget)
    scores=np.asarray([credit([reported(r['metrics'][h]) for h in r['history']],limit) for r in records])
    values=np.vstack([v[choices].max(1) for v in scores])
    solutions=[]
    for j,w in enumerate(width):
        keep=np.arange(len(width))!=j
        same=keep&(width==w)
        def optimum(mask):
            require(not mask[j] and mask.any(),'fit overlap')
            col=values[mask].mean(0).argmax()
            return choices[col].tolist()
        solutions.append(dict(global_fit=optimum(keep),width_fit=optimum(same if same.any() else keep)))
    return solutions


def altered(model,limit):
    # Move the new deadline to the model's native 2 ns in log space. The
    # covariance and all residuals remain unchanged if observations follow.
    mu=model.mean.copy()
    mu[:,1]+=math.log(2./limit)
    return replace(model,mean=mu)


def select(v,limit,measure):
    methods=v.static([])
    for name in METHODS:
        prior=[]
        predictor=altered(v.pred[name],limit)
        for j in range(3):
            slot,_=predictor.choose(v.kernel,prior,v.all)
            a,d=measure(v.keys[slot])
            prior.append((slot,(a,2.*d/limit)))
        methods[name]=[i for i,_ in prior]
    return {name:[v.keys[i] for i in ids] for name,ids in methods.items()}


def load(a):
    expected=parents(a.bank,'fit')
    db=db_open(a.scratch/'fixed.sqlite')
    config=json.loads(db.execute('select meta from job').fetchone()[0])
    require(config['parents']==sha(raw(expected)) and config['part']=='fit'
        and config['engine'] in (exhaust.code(),exhaust.ORIGINAL_CAPTURE) and config['tech']==stamp(),
        'different dense capture')
    records=[json.loads(zlib.decompress(b)) for b, in db.execute('select item from records order by idx')]
    db.close()
    require([r['i'] for r in records]==[i for i,row in expected[160:192]],'incomplete panels')
    inputs=[]
    for name in ('joint','scramble','policy'):
        for seed in (5171,6513,3571):
            inputs.append((name,a.scratch/'final'/(name+'-'+str(seed)+'.safetensors')))
    for name in ('linear','kernel','aig'):
        inputs.append((name,a.scratch/'final'/(name+'.safetensors')))
    nets,weights=advisors(inputs)
    return dict(source=config,weights=weights,limits=LIMITS,code=sha(Path(__file__).read_bytes())),records,nets,dict(expected)


def evaluate(offers,measured,limit):
    labels=dict(zip(measured,credit(list(measured.values()),limit),strict=True))
    credit_by_arm={k:max(labels[h] for h in ids) for k,ids in offers.items()}
    return dict(limit=limit,feasible=max(labels.values())>0,offers=offers,utility=credit_by_arm)


def summarize(rows,budget):
    key='slots'+str(budget)
    names=sorted(rows[0][key][0]['offers'])
    data={k:np.array([[d['utility'][k] for d in r[key]] for r in rows]) for k in names}
    feasible=np.array([[d['feasible'] for d in r[key]] for r in rows])
    methods={}
    for name,values in data.items():
        methods[name]=dict(credit=float(values.mean()),timely=int((values>0).sum()),
               optimum=int((values>=100.-1.e-8).sum()),by_limit=values.mean(0).tolist(),
               joint_minus_this=paired(data['joint'].mean(1),values.mean(1)))
    return dict(timely_possible=int(feasible.sum()),by_limit=feasible.sum(0).tolist(),methods=methods)


def run(a):
    torch.set_num_threads(1)
    start=cpu()
    cfg,records,nets,bank=load(a)
    tables={(i,b):fit(records,t,b) for i,t in enumerate(LIMITS) for b in (1,3)}
    lib=library()
    result=[]
    for j,r in enumerate(records):
        row=bank[r['i']]
        field=Field(Site.synthetic(row),lib).explore()
        require(r['parent']==row['digest'] and r['panel']==field.seal()
            and r['history']==[h for plan,h in field.history] and
            field.graph.keys()==r['metrics'].keys()==r['proof'].keys(),'wrong dense panel')
        v=Jurors.explore(field,nets)
        lookup={h:reported(vals) for h,vals in r['metrics'].items()}
        data=dict(i=r['i'],parent=r['parent'],panel=r['panel'],forecasts=v.signature(),slots1=[],slots3=[])
        for pos,limit in enumerate(LIMITS):
            selections=select(v,limit,lookup.__getitem__)
            for budget in (1,3):
                choices={k:ids[:budget] for k,ids in selections.items()}
                for name,slots in tables[pos,budget][j].items():
                    choices[name]=[r['history'][slot] for slot in slots]
                data['slots'+str(budget)].append(evaluate(choices,lookup,limit))
        result.append(data)
        if j%4==0:print('panels',j+1,round(cpu()-start,2),flush=True)
        gc.collect()
    stats={str(b):summarize(result,b) for b in (1,3)}
    data=raw(dict(config=cfg,records=result,summary=stats))
    if a.check:require(data==gzip.decompress(a.out.read_bytes()),'timing sensitivity changed')
    else:a.out.write_bytes(gzip.compress(data,mtime=0))
    for b,doc in stats.items():
        print('slots',b,'possible',doc['timely_possible'])
        for key,v in sorted(doc['methods'].items(),key=lambda it:-it[1]['credit']):
            print(key,round(v['credit'],4),v['timely'],v['optimum'],v['joint_minus_this'])
    print(sha(data),round(cpu()-start,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','scratch','out'):p.add_argument(k,type=Path)
    p.add_argument('--check',action='store_true')
    run(p.parse_args())

