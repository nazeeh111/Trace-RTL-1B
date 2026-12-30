"""Estimate prediction errors over every candidate on the 32 dense panels.

These complete panels fitted the fixed triples. No neural or ridge
estimator used their labels for prediction training, calibration, or
tuning. Do not use these numbers to infer out-of-sample performance of
the fitted fixed portfolios. This is a diagnostic on a separate set of
parents from the primary 99-parent comparison.
"""
from comparison import (Path,argparse,parents,raw,sha,require,db_open,json,zlib,
    Field,Site,Jurors,library,torch,advisors,paired,cpu,gc,np,stamp)
from ballot import reported,Forecast,LearnedForecast,cdf
import exhaust
import gzip
import math


def discordance(truth,prediction,bound):
    i,j=np.triu_indices(len(truth),k=1)
    gap=truth[i]-truth[j]
    ordered=prediction[i]-prediction[j]
    keep=np.abs(gap)>=bound
    require(keep.any(),'no informative pairs')
    sign=(gap*ordered)[keep]
    return float(np.mean((sign<0)+.5*(sign==0)))


def errors(labels,forecast,start):
    actual=labels[start:]
    pred=forecast.mean[start:]
    std=forecast.std[start:]
    chance=cdf((math.log(2.)-pred[:,1])/std[:,1])
    relative=np.expm1(pred-np.log(actual))
    return dict(area_rel=float(np.abs(relative[:,0]).mean()),
        delay_rel=float(np.abs(relative[:,1]).mean()),
        area_misorder=discordance(np.log(actual[:,0]),pred[:,0],math.log(1.01)),
        delay_misorder=discordance(actual[:,1],pred[:,1],.02),
        timing_brier=float(np.mean((chance-(actual[:,1]<=2.))**2)))


def case(i,row,track,lib,nets):
    f=Field(Site.synthetic(row),lib).explore()
    require(track['i']==i and track['parent']==row['digest'] and track['panel']==f.seal()
            and f.graph.keys()==track['metrics'].keys()==track['proof'].keys(),'wrong panel')
    jurors=Jurors.explore(f,nets)
    require(jurors.keys[:2]==f.prior[:2] and len(jurors.keys)==len(track['metrics']),'aliases')
    signature=jurors.signature()
    labels=np.array([reported(track['metrics'][h]) for h in jurors.keys])
    observed=[(j,labels[j]) for j in range(2)]
    # Separate the marginal estimator from the learned covariance structure.
    joint=jurors.pred['joint']
    require(isinstance(joint,LearnedForecast),'missing joint estimator')
    methods=dict(jurors.pred)
    methods['joint_fixed_covariance']=Forecast(joint.mean,joint.std)
    blocks=joint.covariance.copy()
    blocks[::2,1::2]=0.
    blocks[1::2,::2]=0.
    methods['joint_separate_channels']=LearnedForecast(joint.mean,joint.std,blocks)
    scores={}
    for name,model in methods.items():
        adjusted=model.conditional(jurors.kernel,observed)
        scores[name]=dict(before=errors(labels,model,2),after=errors(labels,adjusted,2))
    return dict(i=i,parent=row['digest'],panel=f.seal(),forecasts=signature,
                observations=jurors.keys[:2],assessed=len(jurors.keys)-2,scores=scores)


def compare(rows):
    # All reported quantities are errors. Positive paired reductions favor the joint estimator.
    sample=rows[0]['scores']
    keys=list(sample['joint']['before'])
    measures={}
    for stage in ('before','after'):
        populations={}
        for metric in keys:
            x={name:np.array([r['scores'][name][stage][metric] for r in rows]) for name in sample}
            populations[metric]={name:dict(mean=float(v.mean()),loss_reduction=paired(v,x['joint']))
                                 for name,v in x.items()}
        measures[stage]=populations
    within={}
    for metric in keys:
        x,y=[np.array([r['scores']['joint'][s][metric] for r in rows]) for s in ('before','after')]
        within[metric]=paired(x,y)
    return dict(errors=measures,feedback_reduction=within)


def run(a):
    t=cpu()
    torch.set_num_threads(1)
    pool=parents(a.book,'fit')
    db=db_open(a.run/'fixed.sqlite')
    config=json.loads(db.execute('select meta from job').fetchone()[0])
    require(config['parents']==sha(raw(pool)) and config['part']=='fit' and
           config['engine'] in (exhaust.code(),exhaust.ORIGINAL_CAPTURE)
           and config['tech']==stamp(),'fixed captures')
    records=[json.loads(zlib.decompress(b)) for b, in db.execute('select item from records order by idx')]
    db.close()
    require(len(records)==32,'incomplete dense set')
    files=[]
    for name in ('joint','scramble','policy'):
        for seed in (5171,6513,3571):
            files.append((name,a.run/'final'/(name+'-'+str(seed)+'.safetensors')))
    for name in ('linear','statistics','kernel','affine','aig','cuts','shuffle'):
        files.append((name,a.run/'final'/(name+'.safetensors')))
    nets,weights=advisors(files)
    info=dict(code=sha(Path(__file__).read_bytes()),study=config,weights=weights)
    lib=library()
    rows=[]
    for j,((i,r),y) in enumerate(zip(pool[160:192],records,strict=True)):
        rows.append(case(i,r,y,lib,nets))
        if j%8==0:
            print('panels',j+1,round(cpu()-t,2),flush=True)
            gc.collect()
    summary=compare(rows)
    doc=dict(config=info,records=rows,summary=summary)
    payload=raw(doc)
    if a.check:
        require(gzip.decompress(a.out.read_bytes())==payload,'different dense diagnostic')
    else:a.out.write_bytes(gzip.compress(payload,mtime=0))
    print('graphs',sum(v['assessed'] for v in rows),'digest',sha(payload),round(cpu()-t,2),flush=True)
    for stage in ('before','after'):
        print(stage)
        for metric,results in summary['errors'][stage].items():
            print(metric,' '.join(f"{k} {v['mean']:.5f}" for k,v in sorted(results.items(),key=lambda kv:kv[1]['mean'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','run','out'):p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    run(p.parse_args())

