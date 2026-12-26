"""Secondary physical control on a named case, with the original recipe.

Independently recheck and route every timing-eligible mapped baseline twice
on the same die. Compare only when all required pairs are reproducible.
This diagnostic neither replaces the registered choice nor retunes it.
"""
import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'forge'/'evaluation'))
from route_panel import (verify,environment,h,hashed,collect,read,require,MAPS,
                         digest,cpu,write,FILES,reference,inspect_source,reason,
                         routed_pair,same_impl,winner,compare)


def stable(rows):
    keys=('source','spec','top','mapped','area','slack','repair','input','side','density',
          'targeted','reload_buffers','routed.v','routed.def','extraction','tie_pins',
          'placement_slack','meets')
    a,b=[r['record'] for r in rows]
    return (rows[0]['key']!=rows[1]['key'] and
            all(m.get('verified') and m.get('cec') and not m.get('error') and m['violations']==0
                and m['electrical_violations']==0 and math.isfinite(m['slack']) and m['area']>0
                and m['meets']==(m['slack']>=0) for m in (a,b)) and
            all(a[k]==b[k] for k in keys) and a.get('sizing_sha')==b.get('sizing_sha'))


def evaluate(a,design,seal,stamp):
    key=design['id']
    top=design['top']
    core=collect(a.results,design,seal['recipe'],a.arms,stamp)
    require(core['eligible'],'not eligible')
    src=(a.inputs/design['file']).resolve()
    require(src.is_relative_to(a.inputs.resolve()),'nonlocal source')
    source=src.read_bytes()
    identity=digest(source)
    require(identity==design['sha256'],'source identity')
    refs={k:read(a.results/key/'references'/(k+'.json')) for k in MAPS}
    selected=winner(refs)
    side=max(64,8*math.ceil((math.sqrt(refs['abc']['area']/.29)+6)/8))
    primary=a.routes/key
    require(primary.is_dir(),'run primary routing first')
    plans={}
    for method in a.arms:
        entry=read(primary/(method+'.json'))
        best=core['arms'][method]['best']
        require(entry['request']==hashed([stamp,design,method,best]) and entry['choice']==best,
                'different routing input')
        plans[method]=entry
    # A failure against either registered comparator cannot gain credit here.
    require(any(r['verified'] for r in plans.values()),'no primary route win')
    root=a.out/key
    root.mkdir(parents=True,exist_ok=True)
    start=cpu();w=time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        _,canonical=inspect_source(source,top,Path(tmp)/'front',design['benchmark'])
    unique={}
    results={}
    charged=0.
    lost=[]
    valid=[]
    schedule=['abc']+([selected] if selected!='abc' else [])+[k for k in MAPS if k not in ('abc',selected)]
    for method in schedule:
        ref=refs[method]
        if not ref['valid']:
            results[method]=dict(status='mapped deadline',area=ref['area'],slack=ref['slack'])
            continue
        mapped=ref['second']['impl']['sha']
        tag=unique.setdefault(mapped,method)
        request=hashed([stamp,identity,top,h(Path(__file__)),method,ref,tag,side])
        path=root/(method+'.json')
        if path.exists():
            item=read(path)
            require(item['request']==request and item['digest']==hashed(item['data']),'changed baseline')
            report=item['data']
        else:
            t=cpu()
            report=dict(method=method,shared_with=tag,verified=False,new_cpu=0.,mapped=mapped)
            try:
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    work=Path(tmp)/'mapping'
                    run=reference(work,source,top,canonical,method)
                    require(run['valid'] and run['source']==identity and same_impl(
                             run['second']['impl'],ref['second']['impl']),'mapping changed')
                    require(run['second']['spec']==refs['abc']['second']['spec'],'different specification')
                    report['replay']=run
                    dirs=[]
                    for stage in ('first','second'):
                        replay=run[stage]
                        d=work/stage
                        write(d/'audit.json',dict(verified=run['verified'],source=identity,top=top,
                               spec=replay['spec'],mapping=method,original_impl=replay['impl']))
                        dirs.append(d)
                    rows,new=routed_pair(primary,stamp,a.platform,side,dirs,'original',tag,mapped,
                                         identity,top,run['second']['spec'])
                    report.update(routes=rows,new_cpu=new,verified=stable(rows))
            except Exception as exc:report['reason']=reason(exc)
            report['cpu']=cpu()-t
            write(path,dict(request=request,data=report,digest=hashed(report)))
        results[method]=report
        charged+=report['cpu']
        if not report['verified']:lost.append(method)
        elif report['routes'][0]['record']['meets']:valid.append(method)
    complete=not lost and 'abc' in valid
    candidates={}
    for method,r in plans.items():
        item=dict(primary=r['verified'],all_verified=False,saving=0.)
        if r['verified'] and complete:
            candidate=r['routes'][r['choice']['result']]
            checks={style:compare(results[style]['routes'],candidate) for style in valid}
            if all(entry['verified'] for entry in checks.values()):
                item.update(all_verified=True,saving=min(entry['saving'] for entry in checks.values()))
            item['comparisons']=checks
        candidates[method]=item
    eligible={k:results[k]['routes'][1]['record']['area'] for k in valid}
    report=dict(design=key,source=identity,execution=stamp,selected=selected,side=side,missing=lost,
                complete=complete,routed_areas=eligible,methods=candidates,
                cpu=charged,invocation_cpu=cpu()-start,wall=time.monotonic()-w,gpu_seconds=0)
    write(root/('summary-'+'-'.join(a.arms)+'.json'),report)
    print(key,complete,lost,eligible,{k:q['saving'] for k,q in candidates.items()},round(charged,1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('inputs','cases','results','platform','routes','out'):p.add_argument(field,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',default=['trace','int8'])
    p.add_argument('--nangate45-2ns',action='store_true',required=True)
    a=p.parse_args()
    seal=verify()
    require(set(a.arms)<=set(seal['recipe']['plans']),'unregistered arm')
    stamp=hashed([seal['identity'],environment()])
    for name,expected in FILES.items():require(h(a.platform/name)==expected,'changed platform')
    cases=read(a.cases)
    for name in a.only:
        selected=[x for x in cases if x['id']==name]
        require(len(selected)==1,'unregistered design')
        evaluate(a,selected[0],seal,stamp)
