"""A disjoint diagnostic for a verified but late default implementation.

The ordinary evaluator abstains on such a case, as does the local tool.
Run the same proposal policies and budgets exactly once here. Never
count these attempts in the ordinary panel or install a diagnostic RTL.
An unverified source, comparator or rewrite cannot qualify.
"""
from plans import check,raw,digest,Path
from unittest.mock import patch
import tempfile,json,math,time
import audit
import optimize as frontend
import proof
from procedural import translation
from methods import match,encode
import route_panel as layout


def read(path):return json.loads(path.read_bytes())


def certify(row,src,output,top,canonical,base,independent):
    spec=audit.unrestricted(src) if canonical else src
    check(row.get('verified') and row['top']==top and row['source']==digest(src)
       and row['spec']==digest(spec) and row['candidate']==digest(output)
       and row['mapping']=='abc' and row['proof']=='direct' and row['canonical']==canonical
       and row['all_outputs_defined'] and row['sat'] and raw(row['interface'])==raw(base['second']['interface']),
       'unverified proposal')
    drivers=translation(spec)
    if drivers:
        rec=row['process']
        check(rec['sat'] and rec['defined'] and rec['explicit']==digest(drivers),'process')
    before,after=row['original_impl'],row['result_impl']
    check(proof.same_impl(before,base['second']['impl']) and before['cec'] and after['cec']
       and before['constants']==after['constants'] and before['slack']<0 and not before['met'] and
       after['area']>0 and math.isfinite(after['area']) and math.isfinite(after['slack']) and
       after['met']==(0.<=after['slack']<=2.),'invalid implementation')
    if independent:
        check(row['eqy'] and row['simulation']['count']>0,'missing independent checks')
    return after


def check_twice(root,src,output,top,canonical,base):
    first=audit.audit(root/'check',src,output,top,canonical=canonical,style='abc',replay=False)
    candidate=certify(first,src,output,top,canonical,base,False)
    info=dict(verified=True,area=candidate['area'],slack=candidate['slack'],first=first)
    if not (candidate['met'] and candidate['area']<base['area']):
        info.update(reason='no simultaneous mapped timing repair and area reduction')
        return info
    other=audit.audit(root/'again',src,output,top,canonical=canonical,style='abc',replay=True)
    certify(other,src,output,top,canonical,base,True)
    check(frontend.same(first,other) and first['timing_rescue'] and other['timing_rescue'],
          'independent timing repair mismatch')
    return dict(info,second=other,recovered=True,reason='repeated proof of mapped timing recovery')


def diagnostic(root,src,output,top,canonical,base):
    t=match.cpu()
    result=dict(accepted=False,eligible=False,source=digest(src),candidate=digest(output),
              recovered=False)
    if src==output:result.update(reason='unchanged')
    else:
        try:
            v=check_twice(root,src,output,top,canonical,base)
            if v.get('recovered'):
                # Store bytes for an independent layout replay only.
                target=root.parent/(digest(output)+'.v')
                if target.exists():check(target.read_bytes()==output,'conflicting candidate')
                else:target.write_bytes(output)
            result.update(v)
        except Exception as exc:result['reason']=proof.reason(exc)
    result.update(cpu=round(match.cpu()-t,6))
    return result


def references(directory,key,src,top):
    refs={}
    for style in match.MAPS:
        item=read(directory/'references'/(style+'.json'))
        check(item['request']==digest(encode([key,style])) and item['source']==digest(src)
            and item['top']==top and item['mapping']==style and item['library']==match.LIB_SHA
            and item['contract']==match.CONTRACT,'unbound baseline')
        if not item.get('verified'):return None
        a,b=item['first'],item['second']
        check(a['spec']==b['spec'] and a['interface']==b['interface'] and b['sat']
            and a['defined'] and b['defined'] and proof.same_impl(a['impl'],b['impl'])
            and a['impl']['cec'] and a['impl']['area']==item['area']>0
            and a['impl']['slack']==item['slack'] and math.isfinite(item['slack'])
            and item['valid']==(item['slack']>=0)==a['impl']['met'],'unverified baseline')
        refs[style]=item
    return refs


def comparison(rows,refs):
    qualified=[s for s in refs if refs[s]['valid']]
    winner=min(qualified,key=lambda s:refs[s]['area'],default=None)
    results=[r for r in rows if r.get('verification',{}).get('recovered')]
    answer=dict(recovered=False,portfolio=winner,smaller=False,accepted=False)
    if not results:return answer
    chosen=min(results,key=lambda r:(r['verification']['area'],r['index']))
    v=chosen['verification']
    return dict(answer,recovered=True,candidate=chosen['candidate'],index=chosen['index'],
        area=v['area'],slack=v['slack'],smaller=bool(winner and v['area']<refs[winner]['area']))


def physical(a,stamp,case,method,src,top,canonical,path,refs,choice):
    side=max(64,8*math.ceil((math.sqrt(refs['abc']['area']/.29)+6)/8))
    dest=a.layouts/'late'/case['id']
    dest.mkdir(parents=True,exist_ok=True)
    key=digest(encode([stamp,case,method,choice,side,layout.FILES]))
    def generate():
        t=match.cpu()
        info=dict(verified=False,accepted=False,choice=choice,routes={},side=side,new_cpu=0.)
        if not choice['recovered']:return dict(info,reason='no simultaneous recovery')
        candidate=(path/(choice['candidate']+'.v')).read_bytes()
        check(choice['candidate']==digest(candidate),'corrupt receipt')
        def pair(sides,name,tag,impl,spec):
            evidence,spent=layout.routed_pair(dest,stamp,a.platform,side,sides,name,tag,
                    impl,digest(src),top,spec)
            info['new_cpu']+=spent
            info['routes'][tag]=evidence
            return evidence
        with tempfile.TemporaryDirectory(dir=dest) as d:
            folder=Path(d)
            try:
                item=check_twice(folder,src,candidate,top,canonical,refs['abc'])
                check(item['recovered'] and item['area']==choice['area']
                     and item['slack']==choice['slack'],'stale layout inputs')
                dirs=[folder/'check',folder/'again']
                impl=item['second']
                spec=impl['spec']
                info['replay']=item
                before=pair(dirs,'original','abc',impl['original_impl']['sha'],spec)
                after=pair(dirs,'candidate',choice['candidate'],impl['result_impl']['sha'],spec)
                info['default']=layout.compare(before,after)
                strong=choice['portfolio']
                if strong and choice['smaller']:
                    p=folder/'strong'
                    ref=proof.reference(p,src,top,canonical,strong)
                    check(ref['valid'] and ref['second']['spec']==spec and
                      proof.same_impl(ref['second']['impl'],refs[strong]['second']['impl']),
                       'different strong comparator')
                    dirs=[p/'first',p/'second']
                    for f,k in zip(dirs,('first','second'),strict=True):
                        match.write(f/'audit.json',dict(verified=True,source=digest(src),top=top,
                                    mapping=strong,spec=spec,original_impl=ref[k]['impl']))
                    control=pair(dirs,'original',strong,ref['second']['impl']['sha'],spec)
                    info['portfolio']=layout.compare(control,after)
                info['verified']=info['default']['verified'] and (strong is None or
                                  info.get('portfolio',{}).get('verified',False))
                info['reason']='diagnostic recovery' if info['verified'] else 'no verified routed recovery'
            except Exception as exc:info['reason']=proof.reason(exc)
        return dict(info,cpu=match.cpu()-t)
    return match.record(dest/(method+'.json'),key,generate)


def run(a,suite,plans):
    check(a.existing and not a.references_only and a.out and a.input,'recovery arguments')
    if a.layouts:
        check(a.platform and all(layout.h(a.platform/k)==v for k,v in layout.FILES.items()),
              'unrecognized platform')
    frozen='dev-'+digest(encode(plans))
    stamp=digest(encode([frozen,match.environment()]))
    for name in a.arms:
        for cfg in plans[name]:suite.prepare(cfg)
    for case in match.manifest(a):
        info=match.summary(case)
        src=(a.input/case['file']).read_bytes()
        top=info['top']
        check(digest(src)==info['sha256'],'changed source')
        key=digest(encode([stamp,info]))
        root=a.out/info['id']
        front=read(root/'front.json')
        check(front['request']==key and front['design']==info,'front mismatch')
        if front['status']!='supported':continue
        refs=references(root,key,src,top)
        if not refs or refs['abc']['valid']:continue
        base=refs['abc']
        check(base['verified'] and base['slack']<0,'timing diagnostic')
        with tempfile.TemporaryDirectory(dir=root) as td:
            module,canonical=match.inspect_source(src,top,Path(td)/'front',case['benchmark'])
        late=digest(encode([key,'timing-recovery',refs]))
        for name in a.arms:
            dest=root/'late'/name
            if a.layouts:
                check((dest/'result.json').is_file(),'missing diagnostic')
            # Keep checkpoint identities separate from the main score.
            with patch.object(match,'trial',diagnostic):
                rows=match.invoke(dest,late,src,info,module,canonical,suite,name,plans[name],
                    base,False,None)
            check(len(rows)==3 and not any(r['accepted'] for r in rows),'unexpected acceptance')
            report=dict(first=comparison(rows[:1],refs),best=comparison(rows,refs),
                    method=name,proposal_cpu=sum(r['proposal_cpu'] for r in rows),
                    verification_cpu=sum(r.get('verification',{}).get('cpu',0.) for r in rows),
                    baseline=base['request'],delivered=digest(src),accepted=False)
            stamp_=digest(encode([late,name,[r['request'] for r in rows]]))
            prev=match.record(dest/'result.json',stamp_,lambda:dict(report))
            check(prev==dict(report,request=stamp_),'changed timing result')
            if a.layouts:
                record=physical(a,stamp,case,name,src,top,canonical,dest,refs,report['best'])
                print(info['id'],name,'late-layout',record['verified'],record['reason'],flush=True)
            else:print(info['id'],name,'late',report['best'],flush=True)
