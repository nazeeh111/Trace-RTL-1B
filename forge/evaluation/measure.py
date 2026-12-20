"""Validate synthesis receipts and compute paired outcomes without reading any RTL."""
from pathlib import Path
from collections import Counter,defaultdict
import json,math,argparse,hashlib,re
import numpy as np

PORTFOLIOS={'abc':('abc',),'best3':('abc','choices','twice'),
            'best8':('abc','area','choices','relaxed','explore','map','fast','twice')}
DRAWS=20000
SEED=92471

def require(condition,text):
    if not condition:raise ValueError(text)

def read(path):
    return json.loads(path.read_bytes())

def metric(x):
    require(type(x) in (int,float) and math.isfinite(x),'finite measurement required')
    return x

def hashed(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def impl(m):
    area=metric(m['area'])
    t=metric(m['slack'])
    require(area>0 and m['cec'] is True and m['met']==(t>=0),'invalid technology result')
    return tuple(m[k] for k in ['area','slack','sha','constants','met','cec'])

def reference(ref,design,k,recipe):
    require(ref['top']==design['top'] and ref['source']==design['sha256'] and ref['mapping']==k
            and ref['library']==recipe['library'] and ref['contract']==recipe['contract'],'wrong reference')
    if not ref['verified']:
        require(ref['valid'] is False,'unverified reference')
        return
    a,b=ref['first'],ref['second']
    require(a['defined'] and b['defined'] and b['sat'] and a['interface']==b['interface']
            and a['spec']==b['spec'] and impl(a['impl'])==impl(b['impl']),'reference disagreement')
    require((ref['area'],ref['slack'],ref['valid'])==
            (a['impl']['area'],a['impl']['slack'],a['impl']['met']),'reference metrics')

def accepted(row,base):
    proof=row['verification']
    a,b=map(proof['evidence'].__getitem__,('check','independent'))
    require(row['status']=='checked' and proof['accepted'] and proof['verified'] and proof['eligible']
            and proof['evidence']['accepted'] and base['valid'],'eligibility')
    require(row['candidate']==proof['candidate']!=row['source']==proof['source']==base['source'],'source binding')
    for item in (a,b):
        require(item['source']==row['source'] and item['candidate']==row['candidate'] and
            item['verified'] and item['eligible'] and item['all_outputs_defined'] and item['sat'] and
            item['mapping']=='abc' and item['top']==base['top'] and item['spec']==base['first']['spec'] and
            item['interface']==base['first']['interface'] and
            impl(item['original_impl'])==impl(base['second']['impl']),'unproved change')
        result=item['result_impl']
        require(impl(result)==impl(a['result_impl']) and result['met'] and result['area']<base['area']
                and result['area']==proof['area'] and result['slack']==proof['slack'],'candidate metrics')
    require(b['eqy'] and b['simulation']['count']>0,'independent proof')
    require(round(1.-proof['area']/base['area'],9)==proof['saved'],'invalid reported gain')
    return b['simulation']['count']

def pick(base,design,trials):
    chosen=min((x for x in trials if x['accepted']),key=lambda r:(r['verification']['area'],r['index']),default=None)
    if chosen:
        v=chosen['verification']
        return dict(result=chosen['candidate'],accepted=True,selected=chosen['index'],area=v['area'],
                    slack=v['slack'],gain=v['saved'])
    return dict(result=design['sha256'],accepted=False,selected=0,area=base.get('area') if base.get('valid') else None,
                slack=base.get('slack') if base.get('valid') else None,gain=0.)

def arm_rows(home,design,base,key,cfg,limit):
    record=read(home/'result.json')
    require(record['method']==key,'arm name')
    trials=[]
    cpu=charged=spent=0.
    statuses=Counter();routes=coverage=patterns=0
    if base.get('valid'):
        for j,params in enumerate(cfg,1):
            r=read(home/f'attempt-{j}.json')
            require(r['index']==j and r['method']==key and r['source']==design['sha256']
                    and r['parameters']==params and r['cpu_before']==cpu,'proposal order or plan')
            cpu+=metric(r['proposal_cpu'])
            v=r.get('verification',{})
            time=metric(v.get('cpu',0.))
            require(time>=0 and r['proposal_cpu']>=0,'negative time')
            charged+=time
            if 'shared_verification' not in r:spent+=time
            require(r['accepted']==v.get('accepted',False),'inconsistent success flag')
            statuses[r['status']]+=1
            if r['accepted']:
                require(cpu<=limit,'over budget')
                patterns+=accepted(r,base)
            t=r.get('trace',{})
            n=t.get('routing_stats',{}).get('states',0)
            routes+=n
            coverage+=int(n>0)
            trials.append(r)
    require(record['proposal_cpu']==round(cpu,6) and record['verification_cpu']==round(charged,6)
            and record.get('actual_verification_cpu',0.)==round(spent,6),'time accounting')
    first=pick(base,design,trials[:1]);best=pick(base,design,trials)
    require(record['first']==first and record['best']==best,'wrong output decision')
    return dict(first=first,best=best,attempts=len(trials),statuses=statuses,patterns=patterns,states=routes,
                active_proposals=coverage,proposal_cpu=cpu,verification_cpu=charged,actual_verification_cpu=spent)

def collect(root,design,recipe,arms,stamp=None):
    key=design['id']
    require(re.fullmatch('[A-Za-z0-9_-]+',key),'unsafe id')
    home=root/key
    front=read(home/'front.json')
    for name,q in front['design'].items():
        require(design[name]==q,'different source metadata')
    if stamp:
        require(front['request']==hashed([stamp,front['design']]),'different evaluation')
    supported=front['status']=='supported'
    require(supported or front['status']=='unsupported','missing eligibility')
    out=dict(design=front['design'],supported=supported,front_cpu=front['front_cpu'],
             issue=front.get('reason'),arms={},references={})
    refs={}
    if supported:
        for k in PORTFOLIOS['best8']:
            ref=read(home/'references'/(k+'.json'))
            require(ref['request']==hashed([front['request'],k]),'different reference request')
            reference(ref,design,k,recipe)
            refs[k]=ref
            out['references'][k]={j:ref.get(j) for j in ('valid','verified','area','slack','reason','cpu','wall')}
    base=refs.get('abc',{})
    out['eligible']=bool(base.get('valid'))
    for k,subset in PORTFOLIOS.items():
        def synth(group):
            if not out['eligible']:return dict(gain=0.,area=None,slack=None,method=None)
            if not all(refs[x]['verified'] for x in group):return None
            name=min((x for x in group if refs[x]['valid']),key=lambda x:refs[x]['area'])
            x=refs[name]
            return dict(gain=round(1.-x['area']/base['area'],9),area=x['area'],slack=x['slack'],method=name)
        out['arms'][k]=dict(first=synth(('abc',)),best=synth(subset),
                            cpu=sum(refs[x]['cpu'] for x in subset) if supported else 0.)
    for key in arms:
        if not (home/key/'result.json').exists():
            out['arms'][key]=None
            continue
        try:
            out['arms'][key]=arm_rows(home/key,design,base,key,recipe['plans'][key],recipe['proposal_cpu'])
        except Exception as e:raise ValueError(f"{design['id']} {key} {e}") from e
    return out

def stats(rows,active):
    """Rows are clustered by the supplied repository identifiers."""
    def arm(k,r,s):
        x=r['arms'][k]
        return x and x[s]
    def estimate(v,sub):
        repos=sorted(set(r['design']['repository'] for r in sub))
        ids={name:i for i,name in enumerate(repos)}
        grouping=[ids[r['design']['repository']] for r in sub]
        n=np.bincount(grouping)
        sums=np.bincount(grouping,weights=np.asarray(v,dtype=np.float64))
        result=dict(n=len(v),mean=float(np.mean(v)),repos=len(repos))
        if len(repos)>=2:
            rng=np.random.Generator(np.random.PCG64(SEED))
            draws=rng.multinomial(len(n),np.full(len(n),1./len(n)),size=DRAWS)
            samples=(draws@sums)/(draws@n)
            result.update(interval=np.percentile(samples,[2.5,97.5]).tolist(),
                          leave_one_out=dict(zip(repos,((sums.sum()-sums)/(n.sum()-n)).tolist())))
        return result
    def summary(k,s):
        sub=[r for r in rows if arm(k,r,s)]
        if not sub:return dict(n=0,missing=len(rows))
        gain=[arm(k,r,s)['gain'] for r in sub]
        valid=[r for r in sub if r['eligible']]
        area=sum(arm('abc',r,s)['area'] for r in valid)
        returned=sum(arm(k,r,s)['area'] for r in valid)
        return dict(**estimate(gain,sub),missing=len(rows)-len(sub),positive=sum(q>0 for q in gain),
                    valid=len(valid),area_reference=area,area_returned=returned,
                    weighted=1.-returned/area if area else None,
                    worst_slack=min((arm(k,r,s)['slack'] for r in valid),default=None))
    def paired(left,right,s):
        sub=[r for r in rows if arm(left,r,s) and arm(right,r,s)]
        if not sub:return dict(n=0,missing=len(rows))
        d=[arm(left,r,s)['gain']-arm(right,r,s)['gain'] for r in sub]
        area_pairs=[(arm(left,r,s)['area'],arm(right,r,s)['area']) for r in sub if r['eligible']]
        return dict(**estimate(d,sub),missing=len(rows)-len(sub),wins=sum(a<b for a,b in area_pairs),
                    losses=sum(a>b for a,b in area_pairs),ties=sum(a==b for a,b in area_pairs),
                    fallback_pairs=len(sub)-len(area_pairs))
    methods=list(PORTFOLIOS)+list(active)
    outcome={}
    for key in methods:
        x={s:summary(key,s) for s in ['first','best']}
        record=[r['arms'][key] for r in rows if r['arms'][key]]
        for field in ('cpu','proposal_cpu','verification_cpu','actual_verification_cpu','states','active_proposals','patterns','attempts'):
            if any(field in a for a in record):x[field]=sum(a[field] for a in record)
        if key in active:
            status=Counter()
            for a in record:status.update(a['statuses'])
            x['statuses']=status
        outcome[key]=x
    comparisons={}
    for left in active:
        right=methods if left in ('trace','int8') else {
            'sparse':['unchanged'],'movement':['movement-off','arbiter'],'arbiter':['masked','retrained'],
            'forecast':['repair'],'compose':['greedy'],'cells':['cells-fixed'],'online':['ignore'],
            'proof-counterexample':['proof-random','proof-local','proof-change']}.get(left,[])
        for k in right:
            if k==left or k not in methods:continue
            comparisons[left+' vs '+k]={s:paired(left,k,s) for s in ['first','best']}
    return dict(n=len(rows),supported=sum(r['supported'] for r in rows),eligible=sum(r['eligible'] for r in rows),
        repositories=len(set(r['design']['repository'] for r in rows)),methods=outcome,contrasts=comparisons)


def report(root,cases,lock,arms,*,development=False):
    require(hashed(lock['recipe'])==lock['identity'] or development,'invalid algorithm commitment')
    recipe=lock['recipe']
    require(set(arms)<=set(recipe['plans']) and len(arms)==len(set(arms)),'unregistered arm')
    require(set(PORTFOLIOS['best8'])==set(recipe['references']),'synthesis recipe mismatch')
    require(len(cases)==len(set(c['id'] for c in cases)) and len(cases)>0,'case list')
    sessions=[read(f) for f in sorted(root.glob('session-*.json'))]
    stamps=set()
    for item in sessions:
        require(item['development']==development and item['frozen']==lock['identity'] and
                item['contract']==recipe['contract'] and item['budget']==recipe['proposal_cpu']
                and item['library']==recipe['library'],'unmatched session')
        stamps.add(hashed([item['frozen'],item['tools']]))
    require(len(stamps)==1,'one pinned execution environment required')
    stamp=stamps.pop()
    rows=[collect(root,c,recipe,arms,stamp) for c in cases]
    totals=stats(rows,arms)
    return dict(frozen=lock['identity'],stamp=stamp,development=development,
                totals=totals,cases=rows,
                bootstrap=dict(cluster='repository',seed=SEED,replicates=DRAWS,interval=[.025,.975]),
                timing=dict(sessions=len(sessions),setup_cpu=sum(t['setup_cpu'] for t in sessions),
                            recorded_cpu=sum(t['execution_cpu'] for t in sessions),
                            recorded_wall=sum(t['execution_wall'] for t in sessions),
                            peak_self=max(t['rss_kib']['self'] for t in sessions),
                            peak_child=max(t['rss_kib']['largest_child'] for t in sessions)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('results','cases','output'):p.add_argument(k,type=Path)
    p.add_argument('--lock',type=Path,default=Path(__file__).with_name('freeze.json'))
    p.add_argument('--arms',nargs='+')
    args=p.parse_args()
    seal=read(args.lock)
    result=report(args.results,read(args.cases),seal,args.arms or list(seal['recipe']['plans']))
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,r in result['totals']['methods'].items():
        print(k,r['best']['n'],r['best'].get('positive'),r['best'].get('mean'),r['best'].get('weighted'))

