"""Audit the frozen whole-design intervention on the full registered roster.

With --build, collect data-only receipts for a point-in-time snapshot.
With no private inputs, recheck a snapshot including proposal budgets,
independent proofs, routing identities, clustered comparisons and exclusions.
This cannot replace repeating synthesis and routing on the sources.
"""
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
from statistics import fmean
import argparse
import copy
import gzip
import hashlib
import json
import math
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from scorecards import MemoryPath,read,proof,clean,keep,LOCK,require,hashed,encode
from measure import collect,PORTFOLIOS
from audits.layout_panel import route_checks,packed_route

FIXED=('classic','spectral','fixedplan','staticplan','structural','fixed')
SEALS=dict(plan='3e6679c910c24a705fc5b4209de96d9a43803a03bd2e212a3454640d40796908',
           sensitivity='9f34147dcaff3ab1b708740eec7fb82ecb47be5dee758c847a7ea5c992560274',
           roster='8ba5978f3cacdea4fda1b9ebca9f8e6fe49dfd553ccf3e30023dfd6a3c809b47',
           ordered='169760201957d438ca414f1fa43357db747526e14ca43f621375b653e7432d59',
           cases='c5f6e139b55b33337466f273566e42b0a7ac4f6767cb1c0c1805d94d29853bf4',
           eligibility='21074d78996f0ef86f25d885da2f822c22c655384d90672e57834d209a85164c')
METHODS=['abc','best3','best8','route','safer_route']


def sha(data):return hashlib.sha256(data).hexdigest()


def frozen(name):
    raw=(HERE/(name+'.json')).read_bytes()
    require(sha(raw)==SEALS[name],'different '+name)
    return json.loads(raw)


def cohort():
    cases={x['id']:x for x in frozen('cases')}
    ordered={x['id']:x for x in frozen('ordered')}
    require(len(cases)==21 and set(cases)==set(ordered),'wrong boundary proof roster')
    for j,(item,s) in enumerate(zip(frozen('roster'),frozen('eligibility'),strict=True)):
        k='extra%02d_'%(j+1)+re.sub('[^a-zA-Z0-9_]','_',Path(item['file']).stem)
        require(s['stamp']['id']==k and s['stamp']['plan']==SEALS['plan'],'changed screening')
        row=dict(id=k,repository=item['project'],group=item['group'])
        if k not in cases:
            yield dict(row,issue=s['reason']),None
            continue
        d=cases[k]
        require(keep(d,'id repository group')==row and 'proof' in s,'screen mismatch')
        origin=ordered[k]
        require(origin['valid'] and origin['proof']['unconditional'] and origin['proof']['defined'] and
                set(origin['proof']['evidence'])=={'ordered','defined','miter'},'boundary not proved')
        yield dict(row,spec=origin['proof']['spec']),d


def algorithm(sensitivity):
    plans=frozen('sensitivity' if sensitivity else 'plan')
    require(len(plans)==50 and all(len(v)==3 for v in plans.values()),'unregistered programs')
    return dict(LOCK['recipe'],plans=plans),'dev-'+hashed(plans)


def checkpoint(root,key,arm,data,info):
    # Copy keys only. Parameters are identical across cases, so store
    # the per-attempt digest, and expand the frozen plans during review.
    rel=key+'/'+arm+'/'
    result=root/rel/'result.json'
    if not result.is_file():return
    r=read(result)
    require(sha((root/rel/'result.v').read_bytes())==r['best']['result'],'stored result changed')
    data[rel+'result.json']=keep(r,'actual_verification_cpu best first method proposal_cpu request verification_cpu')
    if not info['eligible']:return
    for j in range(1,4):
        f=rel+'attempt-%d.json'%j
        event=read(root/f)
        e=clean(event)
        e['parameters']=hashed(e['parameters'])
        if 'shared_verification' in event:e['shared_verification']=event['shared_verification']
        if event['accepted']:
            rtl=root/rel/('candidate-%d.v'%j)
            require(sha(rtl.read_bytes())==event['candidate'],'stored trial changed')
        data[f]=e


def bundle(folder,routing,sensitivity):
    recipe,fingerprint=algorithm(sensitivity)
    result=dict(alternate=sensitivity,mapped={},physical={},layouts={},pending=[],sessions={})
    data=result['mapped']
    for path in sorted(folder.glob('session-*.json')):
        x=read(path)
        result['sessions'][path.name]=keep(x,'arms budget contract development execution_cpu execution_wall frozen '
                                           'library rss_kib setup_cpu tools')
    stamp=session_key(result['sessions'],recipe,fingerprint)
    for entry,case in cohort():
        if case is None:continue
        k=case['id']
        home=folder/k
        refs=home/'references'
        if not all((refs/(m+'.json')).is_file() for m in PORTFOLIOS['best8']):
            result['pending'].append(k)
            continue
        out=collect(folder,case,recipe,list(recipe['plans']),stamp)
        data[k+'/front.json']=keep(read(home/'front.json'),'design front_cpu request status reason')
        for m in out['references']:
            path=k+'/references/'+m+'.json'
            raw=read(folder/path)
            ref=keep(raw,'area contract cpu library mapping request slack source top valid verified wall reason')
            if raw['verified']:
                for v in ('first','second'):ref[v]=proof(raw[v])
            data[path]=ref
        by=result['physical'][k]={}
        for arm in recipe['plans']:
            if not out['arms'][arm]:continue
            checkpoint(folder,k,arm,data,out)
            if (routing/k/(arm+'.json')).is_file():
                by[arm]=packed_route(routing,k,arm,result['layouts'])
    scan=encode(result)
    require(not any(v in scan for v in (b'/home/',b'/tmp/',b'github_pat_',b'ghp_',b'BEGIN PRIVATE',
                        b'file://',b'Authorization:',b'module ',b'assign ',b'always @',b'ssh-rsa ')),'unsafe text')
    return result


def session_key(sessions,recipe,fingerprint):
    stamps=set()
    for rec in sessions.values():
        require(rec['development'] and rec['frozen']==fingerprint and rec['budget']==recipe['proposal_cpu']
                and rec['contract']==recipe['contract'] and rec['library']==recipe['library']
                and rec['tools']['gpu_seconds']==0 and set(rec['arms'])<=set(recipe['plans']),'different session')
        stamps.add(hashed([fingerprint,rec['tools']]))
    require(len(stamps)==1,'tool fingerprint mismatch')
    return stamps.pop()



def expand(records,recipe):
    result={}
    for path,row in records.items():
        if '/attempt-' in path:
            _,method,item=path.split('/')
            entry=recipe['plans'][method][row['index']-1]
            require(hashed(entry)==row['parameters'],'plan digest')
            row=dict(row,parameters=entry)
        result[path]=row
    return result


def integrity(table,out,plans):
    """Bind implementation choices to stored attempts and verify cache hits."""
    key=out['design']['id']
    stamp=table[key+'/front.json']['request']
    ref=table[key+'/references/abc.json']
    for arm in plans:
        if not out['arms'][arm]:continue
        home=key+'/'+arm+'/'
        ids=[]
        if ref['valid']:
            for j in range(1,4):
                q=table[home+'attempt-%d.json'%j]
                ids.append(q['request'])
                if 'shared_verification' in q:
                    source,slot=q['shared_verification']
                    prev=table[key+'/'+source+'/attempt-%d.json'%slot]
                    require('shared_verification' not in prev and q['verification']==prev['verification']
                            and q['source']==prev['source'] and q['candidate']==prev['candidate']
                            and prev['verification']['verified'] and prev['accepted']==q['accepted'],
                            'different evidence reused')
            require(ids[0]==hashed([stamp,arm,0,plans[arm][0],[],ref['request']]),'wrong first proposal')
        request=hashed([stamp,arm,ids if ref['valid'] else ref['request']])
        require(table[home+'result.json']['request']==request,'wrong result hash')


def decisions(b):
    recipe,identity=algorithm(b['alternate'])
    plans=recipe['plans']
    stamp=session_key(b['sessions'],recipe,identity)
    table=expand(b['mapped'],recipe)
    root=MemoryPath(table)
    pending=set(b['pending'])
    physical=b['physical']
    seen=set()
    rows=[]
    actual=Counter()
    used=set()
    measured=[]
    for entry,case in cohort():
        key=entry['id']
        row=dict(entry,observed={},references={})
        rows.append(row)
        if case is None:continue
        seen.add(key)
        if key in pending:
            row.update(issue='pending references',pending=True)
            continue
        out=collect(root,case,recipe,list(plans),stamp)
        require(out['design']==keep(case,'id sha256 group family repository top benchmark'),'input metadata')
        integrity(table,out,plans)
        refs={k:table[key+'/references/'+k+'.json'] for k in out['references']}
        base=refs['abc']
        for k,ref in refs.items():
            if ref['verified']:
                require(ref['first']['spec']==entry['spec']==ref['second']['spec'],'ordered input not proved')
        request=out['arms']['best8']['best']
        row.update(eligible=out['eligible'],references=out['references'],
                   front_cpu=out['front_cpu'],comparators={k:out['arms'][k]['best'] for k in PORTFOLIOS})
        actual['front_cpu']+=out['front_cpu']
        actual['reference_cpu']+=sum(x['cpu'] for x in refs.values())
        if not base['verified']:row['issue']=base['reason']
        elif not base['valid']:row['issue']='default timing'
        elif not request:row['issue']='unverified portfolio'
        # Cost and credit are distinct. Keep actual work even on rows
        # for which one failed reference prevents portfolio credit.
        route_by={}
        for k,run in physical[key].items():
            require(run['method']==k and k in plans and out['eligible'] and request and
                    run['choice']['accepted'] and run['choice']['area']<request['area'],'route eligibility')
            checked=route_checks(run,refs,case,out,stamp,b['layouts'],used)
            item=run['choice']
            signature=(item['result'],item['area'],item['slack'])
            require(signature not in route_by,'two routes for same choice')
            route_by[signature]=dict(checked,route_cpu=run['route_cpu'],cpu=run['cpu'])
            measured.append(route_by[signature])
            actual.update(physical_cpu=run['cpu'],new_route_cpu=run['new_route_cpu'],physical_wall=run['wall'])
        for k in plans:
            v=out['arms'][k]
            if v is None:continue
            view=row['observed'][k]=dict(v)
            actual.update(proposal_cpu=v['proposal_cpu'],verification_cpu=v['actual_verification_cpu'])
            if out['eligible']:
                first_event=table[key+'/'+k+'/attempt-1.json']
                view['first_proposal_cpu']=first_event['proposal_cpu']
                view['first_verification_cpu']=first_event.get('verification',{}).get('cpu',0.)
            view['overshoot']=max(0.,v['proposal_cpu']-recipe['proposal_cpu'])
            for stage in ('first','best'):
                choice=v[stage]
                gains={}
                for baseline,comparison in row['comparators'].items():
                    gains[baseline]=0.
                    if (choice['accepted'] and comparison and comparison['area'] is not None and
                        choice['area']<comparison['area']):
                        gains[baseline]=1.-choice['area']/comparison['area']
                view[stage]=dict(choice,gains=gains)
            best=view['best']
            if best['gains']['best8']>0:
                run=route_by.get((best['result'],best['area'],best['slack']))
                if run is None:view['pending_layout']=True
                else:
                    view['physical']=run['arm']
                    view['routed_gain']=run['saving']
                    view['joint_gain']=min(run['saving'],run['abc_gain'])
                    view['route_cpu']=run['route_cpu']
                    view['layout_with_verification_cpu']=run['cpu']-(
                        physical[key][run['arm']]['new_route_cpu'])+run['route_cpu']
            else:view.update(routed_gain=0.,joint_gain=0.)
    require(len(rows)==43 and seen==set(physical)|pending and not set(physical)&pending,'inconsistent denominator')
    require(len(pending)==len(b['pending']) and {n.split('/')[0] for n in table}==set(physical),'wrong case index')
    require(used==set(b['layouts']),'orphan layouts')
    unique=sum(r['data']['cpu'] for r in b['layouts'].values())
    require(abs(unique-actual['new_route_cpu'])<1.e-3,'layout billing')
    return rows,actual,measured,stamp



def value(row,key,metric='best8',stage='best'):
    """None counts as zero credit in the mean and as pending in pairs."""
    if key=='envelope':
        measured=[value(row,k,metric,stage) for k in FIXED]
        if None in measured:return None
        return max(measured)
    if row.get('pending'):return None
    if 'spec' not in row:return 0.
    v=row['observed'].get(key)
    if v is None:return None
    if metric=='route':return v.get('routed_gain')
    if metric=='safer_route':return v.get('joint_gain')
    return v[stage]['gains'][metric]


def paired(rows,left,right,metric='best8',stage='best'):
    totals=Counter()
    by=defaultdict(list)
    results=[]
    for row in rows:
        x,y=(value(row,k,metric,stage) for k in (left,right))
        diff=None if x is None or y is None else x-y
        totals['pending' if diff is None else 'win' if diff>0 else 'loss' if diff<0 else 'tie']+=1
        by[row['repository']].append(diff)
        results.append(diff)
    if totals['pending']:return totals
    v=[sum(vs) for vs in by.values()]
    require(1<=len(v)<=5,'too many clusters')
    observed=math.fsum(v)
    null=[math.fsum(a*b for a,b in zip(s,v)) for s in product((-1,1),repeat=len(v))]
    return dict(totals,delta=observed/len(rows),
                means={k:fmean(g) for k,g in by.items()},
                leave_out={k:(observed-sum(g))/(len(rows)-len(g)) for k,g in by.items() if len(rows)>len(g)},
                positive=sum(1 for s in v if s>0),
                signs=len(null),nonempty=sum(1 for x in v if x!=0),
                right_tail=sum(x>=observed for x in null)/len(null),
                two_sided=sum(abs(x)>=abs(observed) for x in null)/len(null))


def summarize(rows,k,limit):
    costs=Counter()
    issues=Counter()
    successes=Counter()
    for row in rows:
        event=row['observed'].get(k)
        if not event:continue
        issues.update(event['statuses'])
        costs.update(keep(event,'first_proposal_cpu first_verification_cpu proposal_cpu verification_cpu actual_verification_cpu overshoot '
                               'route_cpu layout_with_verification_cpu'))
        costs['overshooting_cases']+=int(event['proposal_cpu']>limit)
        if event['first']['accepted']:successes['first']+=1
        if event['best']['accepted']:successes['best']+=1
        if 'physical' in event:successes['layouts']+=1
    def stats(metric,stage):
        x=[value(r,k,metric,stage) for r in rows]
        return dict(pending=x.count(None),wins=sum(bool(t) for t in x),mean=fmean(t or 0. for t in x))
    return dict(n=len(rows),costs=costs,attempts=issues,verified_against_default=successes,
                repositories={repo:fmean(value(row,k) or 0. for row in rows if row['repository']==repo)
                              for repo in sorted(set(row['repository'] for row in rows))},
                first={j:stats(j,'first') for j in PORTFOLIOS},
                best={j:stats(j,'best') for j in METHODS})


def analyze(rows,recipe):
    methods=list(recipe['plans'])
    d={k:summarize(rows,k,recipe['proposal_cpu']) for k in methods+['envelope']}
    issues=Counter(r.get('issue','eligible') for r in rows)
    controls=('direct','imitation','noprior','placebo','randomtarget')
    results=dict(n=len(rows),screen=issues,methods=d,against={},comparisons={})
    for metric,stage in [('best8','best'),('best8','first'),('route','best'),('safer_route','best')]:
        key=stage+'_'+metric
        pairs=results['against'][key]={k:paired(rows,'path',k,metric,stage)
                                       for k in methods+['envelope'] if k!='path'}
        rivals={k:d[k][stage][metric]['mean'] for k in methods if k!='path' and not pairs[k].get('pending')}
        leading=sorted(k for k,v in rivals.items() if v==max(rivals.values()))
        results['comparisons'][key]=dict(complete=len(rivals),leaders=leading,
                                         delta=min((pairs[k]['delta'] for k in leading),default=None))
    if rows[0]['group']=='CPU':
        # Keep primary criteria separate. A comparator that is still
        # pending cannot be treated as providing evidence of a benefit.
        c=results['comparisons']['best_best8']
        winners=c['leaders']
        pairs=results['against']['best_best8']
        routed=results['against']['best_route']
        criteria=dict(all_comparisons=c['complete']==len(methods)-1,
                      margin=bool(winners) and c['delta']>.02,
                      repositories=bool(winners) and all(pairs[k]['positive']>=3 for k in winners),
                      leaveout=bool(winners) and all(min(pairs[k]['leave_out'].values())>0 for k in winners),
                      routed=bool(winners) and all(routed[k].get('delta',0)>0 for k in winners),
                      controls=all(pairs[k].get('delta',0)>0 for k in controls))
        results['criteria']=criteria
        results['passed']=all(criteria.values())
    return results


def review(b):
    rows,actual,measured,stamp=decisions(b)
    recipe,fingerprint=algorithm(b['alternate'])
    by=defaultdict(list)
    for row in rows:by['EPFL' if row['group'].startswith('EPFL ') else row['group']].append(row)
    require(len(by['CPU'])==16 and sorted(map(len,by.values()))==[7,16,20],'groups')
    panels={k:analyze(v,recipe) for k,v in by.items()}
    sessions=list(b['sessions'].values())
    detail=dict(setup_cpu=sum(r['setup_cpu'] for r in sessions),
                process_including_setup_cpu=sum(r['execution_cpu'] for r in sessions),
                process_wall_sum=sum(r['execution_wall'] for r in sessions),
                peak_self_kib=max(r['rss_kib']['self'] for r in sessions),
                peak_child_kib=max(r['rss_kib']['largest_child'] for r in sessions))
    return dict(frozen=fingerprint,stamp=stamp,receipt=hashed(b),panels=panels,layouts=len(b['layouts']),
                measured=measured,cases=rows,charged=actual,sessions=len(sessions),session_totals=detail,gpu_seconds=0)



def test(b):
    from copy import deepcopy
    accepted=next((p for p,q in b['mapped'].items() if '/attempt-' in p and q['accepted']),None)
    if accepted:
        for key in ('eqy','sat','all_outputs_defined'):
            trial=deepcopy(b)
            trial['mapped'][accepted]['verification']['evidence']['independent'][key]=False
            try:decisions(trial)
            except (ValueError,KeyError):pass
            else:raise AssertionError('accepted tampered '+key)
    for key in ('parameters','proposal_cpu'):
        if not accepted:break
        trial=deepcopy(b)
        trial['mapped'][accepted][key]=9999
        try:decisions(trial)
        except (ValueError,KeyError):pass
        else:raise AssertionError('accepted tampered '+key)
    for k,rec in b['layouts'].items():
        if rec['data']['input']!='candidate':continue
        trial=deepcopy(b)
        trial['layouts'][k]['data']['slack']=-10.
        trial['layouts'][k]['digest']=hashed(trial['layouts'][k]['data'])
        try:decisions(trial)
        except (ValueError,KeyError):pass
        else:raise AssertionError('accepted tampered routing')
        break
    # Check cluster denominator with uneven clusters, one zero effect
    # and one reversal. The zero effect still contributes both signs.
    def fake(repo,x):
        return dict(repository=repo,spec='case',observed={
            'a':dict(routed_gain=max(0,x)),'b':dict(routed_gain=max(0,-x))})
    rows=[fake('A',.25),fake('A',.125),fake('B',-.25),fake('C',0.)]
    result=paired(rows,'a','b','route')
    require(result['delta']==.03125 and result['two_sided']==1. and result['right_tail']==.5 and
            result['positive']==1 and result['leave_out']['A']==-.125,'cluster test')
    rows[-1]['pending']=True
    require(paired(rows,'a','b','route')['pending']==1,'unfinished pair')


def main(a):
    name='sensitivity' if a.sensitivity else 'primary'
    src=a.dest/(name+'.json.gz')
    out=a.dest/(name+'-report.json')
    if a.build:
        b=bundle(*a.build,a.sensitivity)
        stats=review(b)
        if a.test:test(b)
        a.dest.mkdir(exist_ok=True,parents=True)
        src.write_bytes(gzip.compress(encode(b),compresslevel=8,mtime=0))
        out.write_bytes(encode(stats)+b'\n')
    else:
        b=json.loads(gzip.decompress(src.read_bytes()))
        require(b['alternate']==a.sensitivity,'different profile')
        stats=review(b)
        require(encode(stats)==encode(read(out)),'receipt differs')
        if a.test:test(b)
    print(name,stats['receipt'],stats['layouts'],stats['charged'])
    for g,s in stats['panels'].items():
        print(g,s['n'],s['screen'],s['comparisons'])
        for k in (a.arms or ['path','classic','direct','fixedplan','envelope']):
            y=s['methods'][k]
            print(k,*[(j,r['wins'],r['pending'],round(r['mean']*100,5)) for j,r in
                       [('first',y['first']['best8']),*y['best'].items()]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE/'receipts')
    p.add_argument('--build',nargs=2,type=Path,metavar=('MAPPED','LAYOUTS'))
    p.add_argument('--sensitivity',action='store_true')
    p.add_argument('--test',action='store_true')
    p.add_argument('--arms',nargs='+')
    main(p.parse_args())

