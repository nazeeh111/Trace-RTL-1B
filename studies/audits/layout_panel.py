"""Reconcile repeated public OpenROAD measurements with the frozen mapped panel.

Verification here checks proof metadata and independent route identities.
Re-execution from circuit sources remains necessary to reproduce the measurements.
"""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import gzip
import math
from collections import Counter,defaultdict
import copy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scorecards import (read,keep,proof,review,encode,require,hashed,roster,FILES as DEST)
from route_panel import MAPS,FILES,compare,winner
from measure import accepted,impl

ARMS=('trace','int8','fixed','compact','off','shuffle','editor','q25','q35')


def packed_route(root,key,arm,layouts):
    item=read(root/key/(arm+'.json'))
    entry=keep(item,'choice comparator cpu default design execution gpu_seconds method new_route_cpu '
                    'portfolio reason request route_cpu saving verified wall')
    if 'verification' in item:
        raw=item['verification']
        check=dict(accepted=raw['accepted'])
        for k in ('check','independent'):
            if k in raw:check[k]=proof(raw[k])
        entry['verification']=check
    if 'reference' in item:
        r=item['reference']
        record=keep(r,'area contract cpu library mapping request slack source top valid verified wall')
        if r['verified']:record.update({k:proof(r[k]) for k in ('first','second')})
        entry['reference']=record
    routes=entry['routes']={}
    for name,visits in item['routes'].items():
        routes[name]=[]
        for visit in visits:
            h=visit['key']
            row=visit['record']
            sealed=read(root/key/'implementations'/(h+'.json'))
            require(sealed==dict(key=h,digest=hashed(row),data=row),'incorrect checkpoint')
            require(layouts.setdefault(h,sealed)==sealed,'receipt conflict')
            routes[name].append(h)
    return entry


def pack(root,cases,arms):
    bundle=dict(cases=read(cases),runs={},layouts={})
    for case in bundle['cases']:
        key=case['id']
        bundle['runs'][key]={}
        for arm in arms:
            entry=packed_route(root,key,arm,bundle['layouts'])
            bundle['runs'][key][arm]=entry
    data=encode(bundle)
    require(not any(k in data for k in (b'/home/',b'/tmp/',b'ghp_',b'github_pat_',b'BEGIN PRIVATE',
            b'file://',b'Authorization:',b'module ',b'assign ',b'always @')),'unfiltered artifacts')
    return bundle


def route_checks(run,refs,case,expected,stamp,layouts,used,*,targeted='guarded'):
    require(targeted=='guarded' or targeted is False,'unsupported sizing method')
    key=case['id']
    arm=run['method']
    chosen=run['choice']
    require(stamp==run['execution'] and chosen==expected['arms'][arm]['best'] and
            run['request']==hashed([stamp,case,arm,chosen]) and run['design']==expected['design'],
            'different design or program')
    require(run['gpu_seconds']==0 and min(run['cpu'],run['route_cpu'],run['new_route_cpu'],run['wall'])>=0
            and run['new_route_cpu']<=run['route_cpu']+.001,'cost')
    routes=run['routes']
    rec=dict(id=key,arm=arm,mapped=chosen['accepted'],reason=run['reason'],saving=0.,
             measured=False,abc_gain=0.,routed=False)
    if not chosen['accepted']:
        require(not routes and not run['verified'] and run['saving']==run['route_cpu']==0 and
                run['reason']=='no verified mapped win','credit on fallback')
        return rec
    base=refs['abc']
    certificate=run['verification']
    # Apply the very same two-map acceptance validator to a fresh pair
    # from the physical study, keeping each implementation checksum.
    pair=dict(accepted=certificate['accepted'],evidence=certificate,verified=True,eligible=True,
              source=case['sha256'],candidate=chosen['result'],area=chosen['area'],slack=chosen['slack'],
              saved=chosen['gain'])
    obs=dict(verification=pair,status='checked',source=case['sha256'],candidate=chosen['result'])
    accepted(obs,base)
    proof_a=certificate['check']
    spec=proof_a['spec']
    method=winner(refs)
    require(method==run['comparator'],'wrong reference selection')
    improve=chosen['area']<refs[method]['area']
    tags={'abc',chosen['result']}
    if improve:tags.add(method)
    require(set(routes)==tags,'route coverage')
    if improve and method!='abc':
        r=run['reference']
        require(r['valid'] and r['verified'] and r['mapping']==method and
                r['source']==case['sha256'] and r['top']==case['top'] and
                r['library']==refs[method]['library'] and r['contract']==base['contract'] and
                (r['area'],r['slack'])==(refs[method]['area'],refs[method]['slack']),'reference changed')
        for k in ('first','second'):
            v=r[k]
            require(v['defined'] and v['sat'] is (k=='second') and v['spec']==spec and
                    v['interface']==base['second']['interface'] and
                    impl(v['impl'])==impl(refs[method]['second']['impl']),'reference implementation')
    seq={}
    cost=0.
    side=max(64,8*math.ceil((math.sqrt(base['area']/.29)+6)/8))
    for tag,keys in routes.items():
        require(len(keys)==len(set(keys))==2,'independent executions')
        result=tag==chosen['result']
        name='candidate' if result else 'original'
        net=proof_a['result_impl']['sha'] if result else refs[tag]['second']['impl']['sha']
        visits=seq[tag]=[]
        for j,h in enumerate(keys):
            require(h==hashed([stamp,case['sha256'],case['top'],spec,net,name,side,tag,j,FILES]),'route key')
            saved=layouts[h]
            used.add(h)
            row=saved['data']
            require(h==saved['key'] and hashed(row)==saved['digest'],'receipt digest')
            require(row['mapped']==net and row['input']==name and row['source']==case['sha256'] and
                    row['spec']==spec and row['top']==case['top'] and row['side']==side and
                    row['density']==.4 and row['repair'] and type(row['targeted']) is type(targeted) and row['targeted']==targeted and
                    row['reload_buffers'],'physical configuration')
            visits.append(dict(record=row))
            cost+=row['cpu']
    require(abs(run['route_cpu']-cost)<1.e-4,'physical cost')
    net=seq[chosen['result']]
    direct=compare(seq['abc'],net)
    require(direct==run['default'],'standard result')
    rec.update(measured=True,abc_gain=direct['saving'],comparator=method)
    if not improve:
        require(not run['verified'] and run['saving']==0 and
                run['reason']=='no mapped gain against portfolio','ineligible outcome')
        return rec
    whole=compare(seq[method],net)
    ok=bool(direct['verified'] and whole['verified'])
    require(whole==run['portfolio'] and ok==run['verified'] and
            run['reason']==('verified' if ok else 'routed win unverified') and
            run['saving']==(whole['saving'] if ok else 0.),'decision mismatch')
    def stats(tag):
        return [[v['record'].get(k) for k in ('area','slack')] for v in seq[tag]]
    return dict(rec,saving=run['saving'],routed=ok,default=stats('abc'),portfolio=stats(method),
                candidate=stats(chosen['result']))


def evaluate(name,bundle,mapped,checked,arms):
    cases=bundle['cases']
    ids={x['id'] for x in cases}
    table={r['design']['id']:r for r in checked['cases']}
    require(len(cases)==len(ids) and ids==set(table)==set(bundle['runs']),'changed denominator')
    used=set()
    rows=[]
    summary=defaultdict(lambda:defaultdict(Counter))
    total=Counter()
    for case in cases:
        key=case['id']
        expected=table[key]
        group=case['group']
        require(expected['design']=={k:case[k] for k in expected['design']},'identity')
        refs={k:mapped[key+'/references/'+k+'.json'] for k in expected['references']}
        entries=bundle['runs'][key]
        require(set(entries)==set(arms),'trial coverage')
        for arm in arms:
            run=entries[arm]
            require(run['method']==arm,'misclassified')
            entry=route_checks(run,refs,case,expected,checked['stamp'],bundle['layouts'],used)
            actual=expected['arms'][arm]
            rows.append(entry)
            summary[group][arm].update(n=1,eligible=int(expected['eligible']),
                   triggered=int(entry['mapped']),routed=int(entry['routed']),abc_wins=int(entry['abc_gain']>0),
                   sum=entry['saving'],abc_sum=entry['abc_gain'],cpu=run['cpu'],proposal_cpu=actual['proposal_cpu'],
                   verification_cpu=actual['verification_cpu'],wall=run['wall'],new_route_cpu=run['new_route_cpu'],
                   route_cpu=run['route_cpu'])
            total.update(cpu=run['cpu'],new_route_cpu=run['new_route_cpu'])
    require(used==set(bundle['layouts']),'unused measurements')
    recorded=sum(r['data']['cpu'] for r in bundle['layouts'].values())
    require(abs(recorded-total['new_route_cpu'])<1.e-3,'unreconciled layout costs')
    for methods in summary.values():
        for key,x in methods.items():
            x['mean']=x['sum']/x['n']
            x['abc_mean']=x['abc_sum']/x['n']
    return dict(sha=hashlib.sha256(encode(bundle)).hexdigest(),execution=checked['stamp'],
                arms=arms,summary=summary,rows=rows,cpu=total['cpu'],gpu_seconds=0,layouts=len(used),
                unique_route_cpu=recorded,methods=len(arms),cases=len(cases))


def tamper(name,values,mapped,checked,arms):
    entry=next(e for rows in values['runs'].values() for e in rows.values() if e['verified'])
    ident=entry['design']['id']
    for action in ('index','proof','slack','shared','charge'):
        saved=copy.deepcopy(values)
        event=saved['runs'][ident][entry['method']]
        seq=event['routes'][entry['choice']['result']]
        if action=='index':event['choice']['selected']+=1
        elif action=='proof':event['verification']['independent']['eqy']=False
        elif action=='shared':seq[1]=seq[0]
        elif action=='charge':event['route_cpu']-=1
        else:
            layout=saved['layouts'][seq[1]]
            layout['data']['slack']=-.01
            layout['digest']=hashed(layout['data'])
        try:evaluate(name,saved,mapped,checked,arms)
        except (KeyError,ValueError):continue
        raise AssertionError('accepted changed '+action)


def main(a):
    arms=list(ARMS)
    name=a.name
    ledger=DEST/(name+'-routed.json.gz')
    output=DEST/(name+'-routed.json')
    mapped=json.loads(gzip.decompress((DEST/(name+'-mapped.json.gz')).read_bytes()))
    checked=review(name,mapped)
    if a.build:
        bundle=pack(*a.build,arms)
    else:bundle=json.loads(gzip.decompress(ledger.read_bytes()))
    metrics=evaluate(name,bundle,mapped,checked,arms)
    if a.test:tamper(name,bundle,mapped,checked,arms)
    if a.build:
        ledger.write_bytes(gzip.compress(encode(bundle),compresslevel=7,mtime=0))
        output.write_bytes(encode(metrics)+b'\n')
    require(encode(metrics)==encode(read(output)),'summary mismatch')
    print(metrics['cases'],metrics['layouts'],metrics['cpu'],metrics['unique_route_cpu'])
    for group,m in metrics['summary'].items():
        print(group)
        for label,v in m.items():
            print(label,v['n'],v['eligible'],v['triggered'],v['routed'],round(v['mean']*100,4),
                  round(v['abc_mean']*100,4),round(v['cpu'],2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=('public','cpu','parameters'))
    parser.add_argument('--build',nargs=2,type=Path,metavar=('ROUTES','CASES'))
    parser.add_argument('--test',action='store_true')
    main(parser.parse_args())
