"""Audit the fixed methods on processor blocks or on legacy RTL-OPT.

The build step needs private results. It checks the full feedback history
and the saved RTL and emits only measurements, digests and failure classes.
The portable step replays the decisions, time accounting and independent
receipt checks. To reprove the designs, reconstruct the inputs and run panel.py.
"""
from pathlib import Path
import argparse
import gzip
import json
import re
import sys
from collections import Counter
from itertools import chain

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'independent'))
from comparison import (LOCK,PORTFOLIOS,require,read,proof,keep,sha,encode,hashed,MemoryPath,
                   session_key,expand,integrity,collect,checkpoint,route_checks,packed_route)

INDEX='6bdd0e3ad1cb6ed973ddb72289ecc200adad74a9ae6a208aae31dfed38c0a40b'
COLLECTIONS={'cpu':(HERE/'enrollment.json',INDEX,42),
             'rtlopt':(HERE/'rtlopt-40.json','ccc5247f53245bba99f60457257884642ec350752908cfda387f21f8a99f4fdf',40),
             'defaults':(HERE.parent/'parameter-cases.json','f0fcb8fb3d5f77f5fadfe3ee05d17ab4a4e1394f29f46035909af99ec76c2a42',11)}
ENGINE='dev-709c448675b87d229fe8e1051a764a23ed8698a72ddbe90a91260151b2599d07'
FIELDS='id sha256 group family repository top benchmark'


def checked(path,seal):
    data=path.read_bytes()
    require(sha(data)==seal,'changed '+path.name)
    return json.loads(data)


def algorithm():
    index=checked(HERE/'enrollment.json',INDEX)
    plans=checked(HERE/'frozen.json',index['plan'])
    require(len(plans)==59 and all(len(x)==3 for x in plans.values())
            and 'dev-'+hashed(plans)==ENGINE,'registered plan')
    return dict(LOCK['recipe'],plans=plans)


def roster(name):
    path,seal,n=COLLECTIONS[name]
    index=checked(path,seal)
    if name!='cpu':
        require(len(index)==len({r['id'] for r in index})==n,'legacy count')
        for case in index:
            yield keep(case,'id group family repository'),case
        return
    subjects=checked(HERE/'subjects.json',index['roster'])
    receipts=checked(HERE/'eligibility.json',index['eligibility'])
    cases=checked(HERE/'cases.json',index['cases'])
    table={c['id']:c for c in cases}
    require(len(subjects)==len({r['id'] for r in subjects})==n and
            len(table)==len(cases)==17,'source counts')
    for s,r in zip(subjects,receipts,strict=True):
        k=s['id']
        t=r['stamp']
        require(t['id']==k and t['cohort']==index['roster'] and t['frontend']==index['frontend'],
                'screen mismatch')
        info=dict(id=k,group=s['category'],family=s['project'],repository=s['project'])
        if k not in table:
            yield dict(info,issue=r['reason']),None
            continue
        c=table.pop(k)
        b=r['boundary']
        require('reason' not in r and keep(c,'id group family repository')==info and
                b['unconditional'] and b['defined'] and set(b['evidence'])=={'ordered','defined','miter'}
                and c['sha256']==r['proof']['sha256'],'unverified input')
        yield dict(info,spec=b['spec']),c
    require(not table,'unindexed inputs')


def message(event):
    # Mirror match.invoke. Only a hash of this private structure leaves
    # the build directory, including for a failing model completion.
    q=event.get('verification',{})
    trace=event.get('trace',{})
    data=dict(program=trace.get('program',''))
    if 'selected_graph' in trace:data['graph_id']=trace['selected_graph']
    if 'moments' in trace:
        data.update({k:trace[k] for k in ('moments','observer','observer_q8')})
    if q.get('verified') and q.get('area') is not None:
        data.update(area=q['area'],slack=q['slack'])
    else:
        why=event.get('reason','')
        data['error']=why if why.startswith('counterexample ') else 'failed'
    return data


def path_summary(trace):
    q=trace.get('stats') or {}
    c=trace.get('choices') or {}
    if not isinstance(c,dict):c={}
    stats=keep(q,'experts requests width mobile queries hypotheses internal_proof path stage expanded')
    # Use only finite scalar fields and known generator labels. An expert
    # query is distinct from actually retaining its candidate in a word.
    stats={k:v for k,v in stats.items() if type(v) in (int,float)}
    if 'guidance_stats' in trace:
        calls=(trace['guidance_stats'] or {}).get('calls',[])
        stats['guided']=len(calls) if isinstance(calls,list) else int(calls)
        if isinstance(calls,list):
            stats['guided_experts']=sum(t.get('experts',0) for t in calls if isinstance(t,dict) and
                                            isinstance(t.get('experts',0),int))
    cells=Counter()
    inventory=Counter()
    if 'members' in c and isinstance(c.get('shape'),list):
        for v in c['members'].values():inventory[v['generator']]+=1
        for tag,count in c['shape']:
            cells[c['members'][tag]['generator']]+=count
        for k in set(cells)|set(inventory):
            require(re.fullmatch(r'[A-Za-z0-9_+.-]{1,40}',k),'invalid generator label')
    if cells:stats.update(cells=dict(cells),inventory=dict(inventory))
    return stats


def reason(raw):
    if not raw:return None
    if raw.startswith('counterexample '):return 'counterexample'
    for phrase in ('timeout','undefined','unsupported','proposal CPU exhausted','proposal CPU exceeded',
                   'no proposal','no verified gain','mapped timing or area criterion not met',
                   'no improvement','timing','equivalence','worker','process failed'):
        if phrase.lower() in raw.lower():return phrase
    return 'other'


def history(folder,table,key,arm,plan,out):
    checkpoint(folder,key,arm,table,out)
    if not out['eligible']:return
    front=table[key+'/front.json']['request']
    base=table[key+'/references/abc.json']['request']
    prior=[]
    for j,cfg in enumerate(plan):
        path=key+'/'+arm+'/attempt-%d.json'%(j+1)
        e=read(folder/path)
        row=table[path]
        require(e['request']==hashed([front,arm,j,cfg,prior,base]),'feedback request')
        row['input_feedback']=hashed(prior)
        prior.append(message(e))
        row['output_feedback']=hashed(prior)
        row['trace_digest']=hashed(e.get('trace',{}))
        row['cause']=reason(e.get('reason'))
        row['activity']=path_summary(e.get('trace',{}))


def bundle(folder,routing,name):
    recipe=algorithm()
    plans=recipe['plans']
    b=dict(name=name,frozen=ENGINE,mapped={},physical={},layouts={},pending=[],sessions={})
    data=b['mapped']
    for path in sorted(folder.glob('session-*.json')):
        r=read(path)
        b['sessions'][path.name]=keep(r,'arms budget contract development execution_cpu execution_wall frozen '
                                      'library rss_kib setup_cpu tools')
    stamp=session_key(b['sessions'],recipe,ENGINE)
    for entry,case in roster(name):
        if case is None:continue
        k=case['id']
        home=folder/k
        front=home/'front.json'
        if (not front.is_file() or (read(front)['status']=='supported' and
            not all((home/'references'/(m+'.json')).is_file() for m in PORTFOLIOS['best8']))):
            b['pending'].append(k)
            continue
        out=collect(folder,case,recipe,list(plans),stamp)
        data[k+'/front.json']=keep(read(front),'design front_cpu request status')
        if not out['supported']:data[k+'/front.json']['reason']=reason(out['issue'])
        for m in out['references']:
            path=k+'/references/'+m+'.json'
            raw=read(folder/path)
            ref=keep(raw,'area contract cpu library mapping request slack source top valid verified wall')
            if raw['verified']:
                for v in ('first','second'):ref[v]=proof(raw[v])
            else:ref['reason']=reason(raw.get('reason')) or 'unverified'
            data[path]=ref
        by=b['physical'][k]={}
        for arm,plan in plans.items():
            if not out['arms'][arm]:continue
            history(folder,data,k,arm,plan,out)
            if routing and (routing/k/(arm+'.json')).is_file():
                by[arm]=packed_route(routing,k,arm,b['layouts'])
    scan=encode(b)
    require(not any(v in scan for v in (b'/home/',b'/tmp/',b'github_pat_',b'ghp_',b'BEGIN PRIVATE',
                    b'file://',b'Authorization:',b'module ',b'assign ',b'always @',b'ssh-rsa ')),'unsafe text')
    return b


def observations(table,key,k,v,base,plans):
    if not base.get('valid'):return []
    rows=[]
    current=hashed([])
    for j in range(1,4):
        row=table[key+'/'+k+'/attempt-%d.json'%j]
        require(row['input_feedback']==current and re.fullmatch('[0-9a-f]{64}',row['trace_digest']),
                'different history')
        current=row['output_feedback']
        q=row.get('verification',{})
        details=keep(row,'candidate cause status proposal_cpu proposal_wall activity shared_verification')
        if 'shared_verification' in row:
            source,slot=row['shared_verification']
            require(source in plans and 1<=slot<=3 and (source!=k or slot<j),'verification cycle')
        x=keep(q,'area slack verified cpu wall accepted')
        if q.get('verified') and x.get('area') is not None:
            require(bool(q['accepted'])==(x['slack']>=0 and x['area']<base['area']),
                    'inconsistent mapped flags')
        rows.append(dict(details,measured=x))
    require(len(rows)==v['attempts'],'missing history')
    return rows


def review(b):
    name=b['name']
    recipe=algorithm()
    plans=recipe['plans']
    require(b['frozen']==ENGINE,'wrong plan')
    stamp=session_key(b['sessions'],recipe,ENGINE)
    table=expand(b['mapped'],recipe)
    root=MemoryPath(table)
    pending=set(b['pending'])
    physical=b['physical']
    seen=set()
    rows=[]
    actual=Counter()
    used=set()
    measured=[]
    selected_paths=set()
    for entry,case in roster(name):
        key=entry['id']
        row=dict(entry,observed={},references={},enrolled=bool(case))
        rows.append(row)
        if case is None:continue
        seen.add(key)
        if key in pending:
            row.update(issue='pending references',pending=True)
            continue
        out=collect(root,case,recipe,list(plans),stamp)
        require(out['design']==keep(case,FIELDS),'input metadata')
        if out['supported']:integrity(table,out,plans)
        front=key+'/front.json'
        selected_paths.add(front)
        refs={k:table[key+'/references/'+k+'.json'] for k in out['references']}
        selected_paths.update(key+'/references/'+k+'.json' for k in refs)
        base=refs.get('abc',{})
        for k,ref in refs.items():
            if ref['verified'] and name=='cpu':
                require(ref['first']['spec']==entry['spec']==ref['second']['spec'],'ordered input')
        price=out['arms']['best8']['best']
        row.update(supported=out['supported'],eligible=out['eligible'],qualified=bool(out['eligible'] and price),
                   references=out['references'],front_cpu=out['front_cpu'],
                   comparators={k:out['arms'][k]['best'] for k in PORTFOLIOS})
        actual['front_cpu']+=out['front_cpu']
        actual['reference_cpu']+=sum(x['cpu'] for x in refs.values())
        if not out['supported']:row['issue']='unsupported'
        elif not base['verified']:row['issue']=base['reason']
        elif not base['valid']:row['issue']='default timing'
        elif not price:row['issue']='unverified portfolio'
        route_by={}
        for k,run in physical[key].items():
            require(k==run['method'] and k in plans and row['qualified'] and run['choice']['accepted']
                    and run['choice']['area']<price['area'],'route eligibility')
            checked=route_checks(run,refs,case,out,stamp,b['layouts'],used)
            item=run['choice']
            signature=(item['result'],item['area'],item['slack'])
            # Two arms may independently recheck exactly the same emitted
            # bytes in one invocation. Authenticate each check and require
            # the same two physical witnesses and decision, even on failure.
            # Layout billing below counts the actual shared work once.
            aliases=route_by.setdefault(signature,{})
            if aliases:
                first=next(iter(aliases))
                require(run['routes']==physical[key][first]['routes'] and
                        dict(checked,arm=first)=={name:aliases[first][name] for name in checked},
                        'inconsistent physical witnesses')
            item=dict(checked,route_cpu=run['route_cpu'],cpu=run['cpu'],new_route_cpu=run['new_route_cpu'])
            aliases[k]=item
            measured.append(item)
            actual.update(physical_cpu=run['cpu'],new_route_cpu=run['new_route_cpu'],physical_wall=run['wall'])
        for k in plans:
            v=out['arms'][k]
            if v is None:continue
            dest=key+'/'+k+'/'
            selected_paths.add(dest+'result.json')
            if not out['supported']:
                require(table[dest+'result.json']['request']==hashed([table[front]['request'],k,'unsupported']),
                        'unsupported fallback')
            if out['eligible']:
                selected_paths.update(dest+'attempt-%d.json'%i for i in range(1,4))
            view=row['observed'][k]=dict(v)
            actual.update(proposal_cpu=v['proposal_cpu'],verification_cpu=v['actual_verification_cpu'],
                          charged_cpu=v['verification_cpu'])
            view['attempt_log']=observations(table,key,k,v,base,plans)
            view['overshoot']=max(0.,v['proposal_cpu']-recipe['proposal_cpu'])
            for stage in ('first','best'):
                choice=v[stage]
                gains={}
                for label,comparison in row['comparators'].items():
                    win=(choice['accepted'] and comparison and comparison['area'] is not None and
                         choice['area']<comparison['area'])
                    gains[label]=1.-choice['area']/comparison['area'] if win else 0.
                view[stage]=dict(choice,gains=gains)
            best=view['best']
            if best['gains']['best8']>0:
                aliases=route_by.get((best['result'],best['area'],best['slack']),{})
                run=aliases.get(k) or (aliases[min(aliases)] if aliases else None)
                if run is None:view['pending_layout']=True
                else:
                    view['physical']=run['arm']
                    view['routed_gain']=run['saving']
                    view['route_cpu']=run['route_cpu']
                    view['layout_with_verification_cpu']=run['cpu']-run['new_route_cpu']+run['route_cpu']
            else:view['routed_gain']=0.
    require(len(rows)==COLLECTIONS[name][2] and seen==set(physical)|pending and not set(physical)&pending,
            'inconsistent denominator')
    require(len(pending)==len(b['pending']) and set(table)==selected_paths,'orphan file or case')
    require(used==set(b['layouts']),'orphan layouts')
    unique=sum(r['data']['cpu'] for r in b['layouts'].values())
    require(abs(unique-actual['new_route_cpu'])<1.e-3,'layout billing')
    for t in b['sessions'].values():
        actual.update(recorded_setup_cpu=t['setup_cpu'],recorded_execution_cpu=t['execution_cpu'],
                      recorded_execution_wall=t['execution_wall'])
    return dict(rows=rows,physical=measured,costs=dict(actual),name=name,stamp=stamp,gpu_seconds=0)


def read_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def save(path,data):
    # Atomic checkpoint. Never mix an incomplete zip with the last review.
    blob=gzip.compress(encode(data),compresslevel=7,mtime=0)
    t=path.with_suffix(path.suffix+'.new')
    t.write_bytes(blob)
    require(read_gz(t)==data,'serialization mismatch')
    t.replace(path)


def main(a):
    if a.build:
        data=bundle(a.build,a.routes,a.name)
        report=review(data)
        save(a.archive,data)
    report=review(read_gz(a.archive))
    print('verified',report['name'],sha(a.archive.read_bytes()),report['stamp'])
    print('costs',report['costs'])
    for r in report['rows']:
        if not r['enrolled']:continue
        done={}
        for arm,v in r['observed'].items():
            g=v['best']['gains']['best8']
            if g:done.setdefault(v['best']['result'],[]).append((arm,g,v.get('routed_gain')))
        if a.next:
            keepers=[]
            for group in done.values():
                if group[0][2] is None:
                    keepers.append(min(group,key=lambda x:((a.next.index(x[0]) if x[0] in a.next else 999),x[0]))[0])
            if keepers:print(r['id'],*keepers)
        else:
            print(r['id'],r.get('issue','qualified'),len(r['observed']),len(done),
                  sum(v[0][2] is None for v in done.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--name',choices=list(COLLECTIONS),default='cpu')
    p.add_argument('--build',type=Path)
    p.add_argument('--routes',type=Path)
    p.add_argument('--next',nargs='+')
    main(p.parse_args())

