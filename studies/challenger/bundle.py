"""Assemble or check a local reproduction bundle using the standard library.

Include only small fitted tensor files, synthetic summaries, synthetic
measurement ledgers, and explicitly named numeric development receipts.
Keep code, toolchains, processor files and host paths outside this bundle.
"""
import argparse
import gzip
import hashlib
import json
import math
import re
import sqlite3
import statistics
import zlib
from pathlib import Path
from truth_bench import testbench


def require(ok,msg):
    if not ok:raise ValueError(msg)


def sha(x):return hashlib.sha256(x).hexdigest()


def canonical(doc):return json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def feed(path):
    b=path.read_bytes()
    if path.name.endswith('.gz'):b=gzip.decompress(b)
    require(not any(k in b for k in (b'/home/',b'/tmp/',b'/Users/',b'endmodule',b'PRIVATE KEY')),
            'local or nonnumeric artifact')
    return json.loads(b)


def tensor(b):
    offset=int.from_bytes(b[:8],'little')
    require(0<offset<1000000 and offset+8<len(b),'tensor header')
    hdr=json.loads(b[8:8+offset])
    size=len(b)-offset-8
    cursor=0
    for _,v in sorted(((k,v) for k,v in hdr.items() if k!='__metadata__'),
                      key=lambda pair:pair[1]['data_offsets'][0]):
        start,stop=v['data_offsets']
        require(0<=start==cursor<=stop<=size,'tensor offsets')
        require(v['dtype']=='F32' and all(type(n) is int and n>=0 for n in v['shape'])
                and math.prod(v['shape'])*4==stop-start,'tensor dimensions')
        cursor=stop
    require(cursor==size,'trailing payload')


def remap_history(scratch):
    """Retain the frozen per-parent RTL results and remove elapsed times."""
    path=scratch/'remap.sqlite'
    require(path.is_file(),'missing RTL measurement history')
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        config=json.loads(db.execute('select meta from job').fetchone()[0])
        rows=[]
        for b, in db.execute('select item from records order by idx'):
            r=json.loads(zlib.decompress(b))
            row={k:r[k] for k in ('i','parent','family','width','reference','selection','proof')}
            keys=('area','slack','met','cec','emitted','rtl','sha')
            row['metrics']={h:{k:v[k] for k in keys} for h,v in r['metrics'].items()}
            rows.append(row)
    finally:
        db.close()
    report=feed(scratch/'remap.json')
    require(report['config']==config,'different RTL report')
    return dict(report,records=rows)


def measurements(row,rtl=False):
    calls=row['metrics']
    require(calls and calls.keys()==row['proof'].keys() and all(v>0 for v in row['proof'].values()),
            'missing BDD evidence')
    for h,v in calls.items():
        require(all(re.fullmatch('[a-f0-9]{64}',k) for k in (h,v['sha' if rtl else 'net']))
                and math.isfinite(v['slack']) and math.isfinite(v['area']) and v['area']>0,
                'implementation evidence')
        if rtl:
            require(v['cec'] and v['emitted'] and v['met']==(v['slack']>=0)
                    and re.fullmatch('[a-f0-9]{64}',v['rtl']),'RTL implementation evidence')


def chosen(row,method):
    ids=row['nominated'][method]
    m=row['metrics']
    require(len(ids)==3,'submission budget')
    return min((h for h in ids if m[h]['slack']>=0),key=lambda h:m[h]['area'],default=None)


def gains(rows,stats,headline,proxy=None):
    """Recompute actual gains, fallback and paired signs without the model stack."""
    rates={k:[] for k in stats['methods']}
    for r in rows:
        measurements(r,rtl=proxy is not None)
        calls=r['metrics']
        b=calls[r['reference']]
        if proxy is None:
            require(r['nominated'].keys()==rates.keys(),'methods changed')
            due={h for ids in r['nominated'].values() for h in ids}
            choices={k:chosen(r,k) for k in rates}
        else:
            src=proxy[r['i']]
            require(all(r[k]==src[k] for k in ('parent','width','family','reference')),'RTL source')
            choices={k:chosen(src,k) for k in rates}
            require(choices==r['selection'],'reranking in second flow')
            due={h for h in choices.values() if h}
        require(calls.keys()==due|{r['reference']},'extra measurements')
        for k,h in choices.items():
            value=0.
            if h and calls[h]['slack']>=0 and b['slack']>=0:
                value=max(0.,100.*(1.-calls[h]['area']/b['area']))
            rates[k].append(value)
    actual=sum(len(r['metrics']) for r in rows)
    require(actual==stats['graphs' if proxy is not None else 'implementations'],'measurement count')
    for k,values in rates.items():
        record=stats['methods'][k]
        require(abs(statistics.mean(values)-record['mean'])<1.e-9
               and sum(x>0 for x in values)==record['improved'],'area savings')
        diff=[x-y for x,y in zip(rates[headline],values,strict=True)]
        paired=record['target_minus_this']
        wins=sum(z>1.e-9 for z in diff)
        losses=sum(z< -1.e-9 for z in diff)
        require(abs(statistics.mean(diff)-paired['points'])<1.e-9 and paired['wins']==wins
                and paired['losses']==losses and paired['ties']==len(rows)-wins-losses,'paired comparison')


def processor(record):
    v=record
    measurements=v['calls']
    graph=v['graph']
    require(len(v['trials'])==2 and graph==v['methods'][v['method']]['winner']
       and v['candidate']==measurements[graph]['rtl'],'trial mismatch')
    for method in v['methods'].values():
        ids=method['choices']
        require(len(ids)==3 and all(h in measurements for h in ids),'development budget')
        timely=[h for h in ids if measurements[h]['slack']>=0]
        choice=min(timely,key=lambda h:measurements[h]['area'],default=None)
        require(method['winner']==choice,'development winner')
    for trial in v['trials']:
        require(all(trial[k] for k in ('verified','sat','eqy','all_outputs_defined'))
                and trial['original_impl']['cec'] and trial['result_impl']['cec']
                and trial['simulation']['count']>=4096,'unverified processor')
        require(all(trial['result_impl'][k]==measurements[graph][k] for k in ('area','slack','sha')),
                'different measured processor')
        if not v['repeated_physical_gain']:continue
        orig=trial['routed_original']
        result=trial['routed_candidate']
        require(result['area']<orig['area'] and all(orig[k]==result[k] for k in
                ('side','density','repair','reload_buffers','targeted')),'unmatched physical trial')
        for route,mapped in ((orig,'original_impl'),(result,'result_impl')):
            require(route['verified'] and route['cec'] and route['meets'] and route['slack']>=0
                  and route['violations']==route['electrical_violations']==0
                  and route['mapped']==trial[mapped]['sha'],'invalid route')
            first=v['trials'][0]['routed_'+route['input']]
            require(all(route[k]==first[k] for k in
                    ('area','slack','mapped','routed.v','routed.def','extraction')),'physical drift')


def sweep(record,receipt,tables):
    outcomes=record['observations']
    require(set(outcomes)==set(record['config']['arms'])
            and {'original','prior','hardware',receipt['method']}<=set(outcomes)
            and set(outcomes)-{'original'}<=receipt['methods'].keys()
            and record['config']['source']==receipt['source'],'sweep arms')
    if record['config'].get('fixed'):
        f=record['fitted']
        require(record['config']['fixed']==sha(canonical(tables)+b'\n')
            and f['panel']==sha(canonical(f['history'])) and len(f['history'])==60
            and f['settings']==dict(receipt['settings'],family='original'),'fixed controls')
        policies=tables['policies']
        default=policies['all']
        by_width=policies['sizes'].get(str(f['width']),default)
        m=f['calls']
        for label,t in (('fixed',default),('per_width',by_width)):
            ids=[f['history'][j][1] for j in t['cards']]
            timely=[h for h in ids if m[h]['met'] and m[h]['cec']]
            require(f['choices'][label]==ids and
                    f['winners'][label]==min(timely,key=lambda h:m[h]['area'],default=None),
                    'fitted processor control')
    for label,output in outcomes.items():
        options=output['methods']
        if label=='original':
            identity=receipt['source']
            baseline=receipt['trials'][0]['original_impl']
        else:
            winner=receipt['methods'][label]['winner']
            baseline=receipt['calls'][winner]
            identity=baseline['rtl']
        require(output['rtl']==identity and all(options['abc'][k]==baseline[k]
                for k in ('area','slack','sha')),'mapping sweep baseline')
        require(len(options)==8 and set(options)==set(record['config']['methods']),'mapping recipes')
        valid={k:v['area'] for k,v in options.items() if v.get('met') and v.get('cec')}
        if valid:require(valid[output['best']]==min(valid.values()),'sweep selection')
        else:require(output['best'] is None,'infeasible sweep')


def example(path,proxy,repeat):
    spec=feed(path/'specification.json')
    key=min(proxy,key=lambda k:proxy[k]['parent'])
    src=proxy[key]
    trial,=[r for r in repeat['records'] if r['i']==key]
    require(spec['training_index']==key and spec['source']['digest']==src['parent']
          and spec['policy']=='joint_adapt','unexpected demonstration source')
    ref=src['reference']
    winner=chosen(src,spec['policy'])
    require(spec['fallback']==(winner is None),'unreported fallback')
    for name,h in (('reference',ref),('proposal',winner or ref)):
        rtl=(path/(name+'.v')).read_bytes()
        v=spec[name]
        require(sha(rtl)==v['rtl']==trial['metrics'][h]['rtl'] and v['graph']==h
               and v['measured']==src['metrics'][h] and v['program']==src['plans'][h],
               'different demonstration implementation')
        require(all(trial['metrics'][h][k]==val for k,val in v['resynthesis'].items()),
               'different demonstration results')
    require((path/'testbench.sv').read_bytes()==testbench(spec),'different testbench')


def pairwise(base,doc,config,seen):
    """Check disjoint samples, budget, training references and paired arithmetic."""
    complete=feed(base/'paired-dense.json.gz')
    trial=feed(base/'paired-transfer.json.gz')
    for result in (complete,trial):
        cfg=result['config']
        require(all(config['models'][k]==v for k,v in cfg['frozen'].items()),'base forecast weights')
        require(cfg['models']==trial['config']['models'],'changed counterfactual models')
        require(cfg['sample']==[v['i'] for v in result['records']],'paired sample')
    for name,ids in trial['config']['models'].items():
        seeds=(0,) if name=='pair_linear' else (823,2213,4603)
        for seed,h in zip(seeds,ids,strict=True):
            blob=(base/'switch'/(name.replace('_','-')+'-'+str(seed)+'.safetensors')).read_bytes()
            tensor(blob)
            require(h==sha(blob),'counterfactual checkpoint')
            header=json.loads(blob[8:8+int.from_bytes(blob[:8],'little')])
            meta=json.loads(header['__metadata__']['trace'])['data']
            require(meta['method']==name and meta['seed']==seed and meta['folds']==4,'cross-fitting')
    def gain(ref,vals):
        if ref['slack']<0:return 0.
        best=min([ref['area']]+[v['area'] for v in vals if v['slack']>=0])
        return 100.*(1.-best/ref['area'])
    require(len(complete['records'])==32 and len(trial['records'])==48,'paired dimensions')
    for r,frame in zip(complete['records'],doc['datasets']['fixed']['records'],strict=True):
        calls=frame['metrics']
        n=len(calls)
        require(r['parent']==frame['parent'] and r['panel']==frame['panel']
                and set(r['keys'])==calls.keys() and r['pairs']==n*(n-1),'exhaustive anchors')
        ref=calls[r['reference']]
        y=[calls[h] for h in r['keys']]
        for arm in r['methods'].values():
            ids=arm['second']
            require(len(ids)==n and all(0<=j<n and i!=j for i,j in enumerate(ids)),'same second action')
            actual=statistics.mean(gain(ref,[y[i],y[j]]) for i,j in enumerate(ids))
            require(abs(actual-arm['gain'])<1.e-9,'wrong dense gain')
    families=('bitclear','borrow','pass')
    require(all(sum(r['family']==f for r in trial['records'])==16 for f in families),'transfer groups')
    for r in trial['records']:
        measurements(r)
        require(2900<=r['i']<3200 and r['parent'] not in seen,'paired source overlap')
        seen.add(r['parent'])
        require(len(set(r['audit']))==6 and r['common'] not in r['audit'],'prediction audit')
        due={r['reference'],*r['audit']}
        for k,ids in r['nominated'].items():
            require(len(ids)==2 and (k.startswith('free_') or ids[0]==r['common']),'two-report budget')
            due.update(ids)
            actual=gain(r['metrics'][r['reference']],[r['metrics'][h] for h in ids])
            require(abs(actual-r['methods'][k]['gain'])<1.e-9,'wrong paired gain')
        require(due==r['metrics'].keys(),'extra pairwise measurements')
    for result in (complete,trial):
        for k,arm in result['summary']['methods'].items():
            actual=statistics.mean(r['methods'][k]['gain'] for r in result['records'])
            require(abs(actual-arm['gain'])<1.e-9,'wrong pairing mean')


def transport(base,seen,parameters):
    study=feed(base/'transport.json.gz')
    rows=study['records']
    cfg=study['config']
    require(not cfg['smoke'] and [r['i'] for r in rows]==cfg['sample']
         and len(rows)==24 and all(2600<=r['i']<2900 for r in rows)
         and all(sum(r['family']==k for r in rows)==8 for k in ('borrow','pass','bitclear')),
         'state study sample')
    require(all(parameters['models'][k]==v for k,v in cfg['weights'].items())
         and cfg['fixed']==parameters['fixed'],'state study weights')
    require(cfg['guides']==['joint','kernel','blend','scramble'],'state study controls')
    for r in rows:
        require(r['parent'] not in seen,'state study source reused')
        seen.add(r['parent'])
        original=r['panels']['original']['history']
        require(set(r['panels'])=={'original',*cfg['guides']},'state study panels')
        for k,panel in r['panels'].items():
            history=panel['history']
            require(panel['queries']==len(history)==len(panel['lineage'])==60
               and panel['seal']==sha(canonical(history))
               and panel['unique']==len(set(h for plan,h in history)),'state panel budget')
            if k=='original':continue
            require(history[:20]==[original[j] for j in cfg['seed_slots']]
                    and panel['lineage'][:20]==cfg['seed_slots'],'changed ancestors')
            for j in range(20,60):
                plan=history[j][0]
                parent=panel['lineage'][j]
                require(0<=parent<j and 0<plan['protected']<1<<r['width']
                    and all(plan[k]==history[parent][0][k] for k in ('cell','tree')),
                    'invalid state intervention')
        eligible={r['reference']}
        for label,keys in r['nominated'].items():
            generator,style=label.split('/')
            if generator=='twin':continue
            history=r['panels'][generator]['history']
            space={h for plan,h in history}
            if style=='restricted':space-={h for plan,h in history[:20]}
            require(len(set(keys))==3 and set(keys)<=space,'state proposal membership')
            eligible.update(keys)
        require(r['decision_maps']==len(eligible),'state study map count')
        plans={h:plan for plan,h in reversed(r['panels']['joint']['history'])}
        for label,alternatives in r['twins'].items():
            twin='twin/'+label.split('/')[1]
            require([x for x,y in alternatives]==r['nominated'][label]
                    and [y for x,y in alternatives]==r['nominated'][twin],'state twin pairing')
            for x,y in alternatives:
                if not plans[x].get('protected'):
                    require(x==y,'changed original')
                elif y not in eligible:
                    # A neutral graph can coincide with another pair's neutral graph.
                    require(not r['plans'][y].get('protected'),'active twin')
    gains(rows,study['summary'],'joint/joint')


def hybrid(base,seen,parameters):
    study=feed(base/'hybrid.json.gz')
    rows=study['records']
    cfg=study['config']
    require(not cfg['smoke'] and [r['i'] for r in rows]==cfg['sample']
          and len(rows)==24 and all(2300<=r['i']<2600 for r in rows)
          and all(sum(r['family']==k for r in rows)==8 for k in ('borrow','pass','bitclear')),
          'hybrid sample')
    trained=dict(parameters['models'],single=[parameters['models']['policy'][0]])
    require(all(trained[k]==v for k,v in cfg['weights'].items()) and cfg['fixed']==parameters['fixed']
            and cfg['basis']==[36,38,40],'hybrid estimators')
    for r in rows:
        require(r['parent'] not in seen,'reused hybrid parent')
        seen.add(r['parent'])
        old=r['panels']['original']['history']
        new=r['panels']['hybrid']['history']
        require(new[:20]==old[:20] and len(old)==len(new)==60
                and r['nominated']['basis_first']==[new[j][1] for j in cfg['basis']],
                'hybrid constructor slots')
        for panel in r['panels'].values():
            require(panel['queries']==60 and panel['seal']==sha(canonical(panel['history']))
                 and panel['unique']==len(set(h for p,h in panel['history'])),'hybrid constructor budget')
        for name,ids in r['nominated'].items():
            space=old if name.startswith('original_') or name in ('fixed','per_width') else new
            require(len(ids)==3 and set(ids)<={h for p,h in space},'hybrid panel membership')
    gains(rows,study['summary'],'policy')


def deadlines(base,data,parameters):
    doc=feed(base/'deadlines.json.gz')
    cfg=doc['config']
    training=data['datasets']['fixed']
    require(cfg['source']==training['config']
           and all(parameters['models'][k]==v for k,v in cfg['weights'].items()),
           'sensitivity study weights')
    for budget in (1,3):
        summary=doc['summary'][str(budget)]
        credit={k:[] for k in summary['methods']}
        possible=0
        for r,src in zip(doc['records'],training['records'],strict=True):
            require(all(r[k]==src[k] for k in ('i','parent','panel')),'sensitivity study panel')
            calls=src['metrics']
            for limit,trial in zip(cfg['limits'],r['slots'+str(budget)],strict=True):
                valid={h:v['area'] for h,v in calls.items() if round(2.-v['slack'],7)<=limit}
                possible+=int(bool(valid))
                require(limit==trial['limit'] and bool(valid)==trial['feasible'] and
                        trial['offers'].keys()==credit.keys(),'deadline or methods')
                for k,ids in trial['offers'].items():
                    require(len(ids)==budget and set(ids)<=calls.keys(),'deadline budget')
                    result=min((valid[h] for h in ids if h in valid),default=0.)
                    score=100.*min(valid.values())/result if result else 0.
                    require(score==trial['utility'][k],'incorrect deadline utility')
                    credit[k].append(score)
        require(possible==summary['timely_possible'],'deadline coverage')
        for k,vals in credit.items():
            method=summary['methods'][k]
            require(abs(statistics.mean(vals)-method['credit'])<1.e-9 and
                    sum(v>0 for v in vals)==method['timely'],'deadline totals')


def inspect(base):
    evidence=feed(base/'evidence.json.gz')
    data=feed(base/'ledger.json.gz')
    summary=feed(base/'analysis.json')
    repeat=feed(base/'remap.json')
    require(summary['receipt']==sha(canonical(evidence)),'evidence digest')
    require(summary['count']==len(evidence['records'])==99 and repeat['results']['sources']==24,
            'missing evaluation')
    gains(evidence['records'],summary,'joint_adapt')
    proxy={r['i']:r for r in evidence['records']}
    subset=[]
    for family in ('bitclear','borrow','pass'):
        subset+=sorted((r['parent'],r['i']) for r in proxy.values() if r['family']==family)[:8]
    require(sorted(i for h,i in subset)==repeat['config']['sample']==[v['i'] for v in repeat['records']]
            and len(subset)==24,'subsample')
    gains(repeat['records'],repeat['results'],'joint_adapt',proxy)
    if (base/'example').is_dir():example(base/'example',proxy,repeat)
    if (base/'crossed.json.gz').is_file():
        secondary=feed(base/'crossed.json.gz')
        require(len(secondary['records'])==24 and len(secondary['summary']['methods'])==16 and
                secondary['config']['sample']==repeat['config']['sample'],'crossed population')
        for row in secondary['records']:
            require(len(row['nominated'])==16 and all(len(set(v))==3 for v in row['nominated'].values())
                    and all(v['queries']==60 for v in row['panels'].values()),'crossed budget')
            require(all(row[k]==proxy[row['i']][k] for k in ('parent','reference','family','width')),
                    'different crossed source')
        require([r['i'] for r in secondary['records']]==secondary['config']['sample'],'crossed rows')
        gains(secondary['records'],secondary['summary'],'joint/joint')
        if (base/'marginals.json').is_file():
            extra=feed(base/'marginals.json')
            require(extra['primary']==sha((base/'evidence.json.gz').read_bytes()) and
                    extra['crossed']==sha((base/'crossed.json.gz').read_bytes()),'marginal identities')
    required={'train':160,'dev':36,'fixed':32,'transfer':99}
    require({k:len(v['records']) for k,v in data['datasets'].items()}==required,'ledger dimensions')
    require(data['tables']==feed(base/'fixed.json'),'frozen fixed portfolio')
    seen=set()
    for key,population in data['datasets'].items():
        for r in population['records']:
            require(r['parent'] not in seen,'reused synthetic parent')
            seen.add(r['parent'])
            measurements(r)
            if key in ('train','dev'):
                require(len(r['chosen'])==(12 if key=='train' else 18)
                        and set(r['chosen'])==r['metrics'].keys(),'training budget')
    for r,v in zip(evidence['records'],data['datasets']['transfer']['records'],strict=True):
        require(all(r[k]==val for k,val in v.items()),'ledger disagreement')
    if (base/'dense.json.gz').is_file():
        dense=feed(base/'dense.json.gz')
        fitted=data['datasets']['fixed']
        cfg=dense['config']
        require(cfg['study']==fitted['config'] and
                all(evidence['parameters']['models'][k]==v for k,v in cfg['weights'].items()),
                'dense sample or checkpoints')
        for r,v in zip(dense['records'],fitted['records'],strict=True):
            require(all(r[k]==v[k] for k in ('i','parent','panel')) and
                 len(set(r['observations']))==2 and set(r['observations'])<=v['metrics'].keys()
                 and r['assessed']+2==len(v['metrics']),'dense coverage')
        for stage,errs in dense['summary']['errors'].items():
            for key,methods in errs.items():
                for name,report in methods.items():
                    values=[r['scores'][name][stage][key] for r in dense['records']]
                    require(abs(statistics.mean(values)-report['mean'])<1.e-9,'diagnostic mean')
    for key,info in evidence['checkpoints'].items():
        file=base/'weights'/info['name']
        require(file.parent==base/'weights' and file.suffix=='.safetensors','unexpected tensor')
        contents=file.read_bytes()
        require(sha(contents)==key,'weight hash')
        tensor(contents)
    if (base/'paired-transfer.json.gz').is_file():pairwise(base,data,evidence['parameters'],seen)
    if (base/'transport.json.gz').is_file():transport(base,seen,evidence['parameters'])
    if (base/'hybrid.json.gz').is_file():hybrid(base,seen,evidence['parameters'])
    if (base/'deadlines.json.gz').is_file():deadlines(base,data,evidence['parameters'])
    if (base/'completion').is_dir():
        from panel_audit import verify as check_complete_panels
        check_complete_panels(base,data,evidence)
    if (base/'singletons.json.gz').is_file():
        check=feed(base/'singletons.json.gz')
        require(check['config']['code']==feed(base/'sources.json')['singletons.py']
                and check['config']['ledger']==sha(canonical(data)) and
                check['groups'].keys()==data['datasets'].keys(),'singleton provenance')
        total=0
        changes=[]
        for name,rows in check['groups'].items():
            for q,r in zip(rows,data['datasets'][name]['records'],strict=True):
                require(all(q[k]==r[k] for k in ('i','parent','panel')),'wrong singleton source')
                measurements(q)
                nearest=min(r['metrics'],key=lambda h:(abs(r['metrics'][h]['slack']),h))
                due={nearest}
                if name=='transfer':
                    require(q['reference']==proxy[q['i']]['reference'],'singleton reference')
                    due.update([q['reference'],*r['nominated']['joint_adapt']])
                require(q['metrics'].keys()==due,'singleton membership')
                for h,v in q['metrics'].items():
                    total+=1
                    if r['metrics'][h]!=v:changes.append([name,q['i'],h])
        require(total==check['measurements'] and sorted(changes)==sorted(check['mismatches']),
                'single-graph remapping discrepancy count')
    if (base/'neighbours.json').is_file():
        table=feed(base/'neighbours.json')
        for train,spec in table.items():
            for name,comparison in spec['comparisons'].items():
                if name=='transfer':values=evidence['records']
                elif name=='paired':values=feed(base/'paired-transfer.json.gz')['records']
                else:values=feed(base/(name+'.json.gz'))['records']
                rec=comparison['records']
                require([r['i'] for r in rec]==[v['i'] for v in values] and
                       max(r['jaccard'] for r in rec)==comparison['summary']['max_jaccard']<1.,
                       'command-profile overlap')
    if (base/'regrets.json').is_file():
        from regrets import build
        def group(name):
            path=base/(name+'.json.gz')
            if path.is_file():return feed(path)['records']
        detail=build(evidence['records'],repeat['records'],group('crossed'),group('paired-transfer'),
                     group('transport'),group('hybrid'))
        require(detail==feed(base/'regrets.json'),'loss summary')
    if (base/'account.json').is_file():
        costs=feed(base/'account.json')
        expected=sha(canonical({k:costs[k] for k in ('studies','weights')}))
        require(expected==costs['observations'],'account identity')
        paths=[p for folder in ('weights','switch','matched') for p in (base/folder).glob('*.safetensors')]
        require({p.name:dict(bytes=p.stat().st_size,sha=sha(p.read_bytes())) for p in paths}
                ==costs['weights'],'checkpoint storage')
        groups={k:v['records'] for k,v in data['datasets'].items()}
        groups['remap']=repeat['records']
        for label,name in [('paired','paired-transfer'),('crossed','crossed'),('transport','transport'),
                           ('hybrid','hybrid')]:
            path=base/(name+'.json.gz')
            if path.is_file():groups[label]=feed(path)['records']
        if (base/'completion').is_dir():
            for panel in ('original','hybrid'):
                tables=feed(base/'completion'/(panel+'.json.gz'))['groups']
                for split,rows in tables.items():
                    key='complete_'+panel+'_'+split
                    groups[key]=rows
                    cost=costs['studies'][key]
                    require(cost['reused']==sum(r['reused'] for r in rows) and
                            cost['measured']==cost['reused']+cost['additional_maps'],'reused count')
        if (base/'factorial.json.gz').is_file():
            cells=feed(base/'factorial.json.gz')['observations']
            groups['factorial']=[r for group in cells for r in group]
            require(costs['studies']['factorial']['base_sources']==len(cells),'factorial sources')
        if (base/'singletons.json.gz').is_file():
            checks=feed(base/'singletons.json.gz')['groups']
            groups['singletons']=[r for group in checks.values() for r in group]
        require(groups.keys()==costs['studies'].keys(),'unaccounted study')
        for k,group in groups.items():
            c=costs['studies'][k]
            require(c['parents']==len(group) and c['measured']==sum(len(r['metrics']) for r in group)
                  and c['timing_misses']==sum(v['slack']<0 for r in group for v in r['metrics'].values()),
                  'measurement accounting')
    receipts={}
    for file in sorted((base/'development').glob('*.json')):
        v=feed(file)
        processor(v)
        receipts[sha(file.read_bytes())]=v
        require({h for ids in v['weights'].values() for h in ids}<=evidence['checkpoints'].keys(),
                'unrecognized processor weights')
    for file in sorted((base/'controls').glob('*.json')):
        doc=feed(file)
        sweep(doc,receipts[doc['config']['trial']],data['tables'])
    if (base/'basis-first.json').is_file():
        control=feed(base/'basis-first.json')
        panel=next(v for v in receipts.values() if v['source']==control['source'] and v['panel']==control['panel'])
        calls=panel['calls']
        require(control['post_hoc'] and control['slots']==[36,38,40] and len(control['choices'])==3
             and control['implementation']==feed(base/'sources.json')['basis_control.py'],'fixed basis policy')
        feasible=[h for h in control['choices'] if calls[h]['slack']>=0]
        require(control['winner']==min(feasible,key=lambda h:calls[h]['area'],default=None),
                'fixed basis winner')
    if (base/'amber-audits.json').is_file():
        archive=feed(base/'amber-audits.json')
        cfg=archive['config']
        panel=next(d for d in receipts.values() if d['source']==cfg['source'] and d['panel']==cfg['panel'])
        calls=panel['calls']
        cap=calls[panel['methods'][cfg['beyond']]['winner']]['area']
        expected={}
        for label,method in panel['methods'].items():
            h=method['winner']
            if h and calls[h]['area']<cap:expected.setdefault(h,[]).append(label)
        require(expected.keys()==archive['trials'].keys(),'missing preferable nominations')
        for h,aliases in expected.items():
            trial=archive['trials'][h]
            proof=trial['proof']
            require(sorted(trial['aliases'])==sorted(aliases)
                 and proof['source']==panel['source'] and proof['candidate']==calls[h]['rtl']
                 and proof['verified'] and proof['eqy'] and proof['sat'] and proof['all_outputs_defined']
                 and proof['original_impl']['cec'] and proof['result_impl']['cec']
                 and proof['simulation']['count']>=4096
                 and all(proof['result_impl'][k]==calls[h][k] for k in ('area','slack','sha')),
                 'wrong additional verification')
    if (base/'interface.json').is_file():
        api=feed(base/'interface.json')
        selected=min(proxy.values(),key=lambda r:r['parent'])
        require(selected['parent']==api['synthetic']['parent'],'interface source')
        for k,v in api['synthetic']['methods'].items():
            require(v['hashes']==selected['nominated'][k] and v['proofs']==3,'synthetic API drift')
        if 'processor' in api:
            panel=next(d for d in receipts.values() if d['source']==api['processor']['parent'])
            for k,v in api['processor']['methods'].items():
                require(v['hashes']==panel['methods'][k]['choices'] and v['proofs']==3,
                        'processor API drift')
    if (base/'cleanroom.json').is_file():
        replay=feed(base/'cleanroom.json')
        require(replay['ledger']==sha((base/'ledger.json.gz').read_bytes())
                and replay['evidence']==sha((base/'evidence.json.gz').read_bytes()),
                'different reconstruction')
        paths=[p for folder in ('weights','switch','matched') for p in (base/folder).glob('*.safetensors')]
        require(replay['weights']=={p.name:sha(p.read_bytes()) for p in paths},'retraining identity')
    if (base/'deployment.json').is_file():
        deploy=feed(base/'deployment.json')
        available=feed(base/'sources.json')
        require(all(available[k]==digest for k,digest in deploy['source'].items()),'different inference code')
        for key,note in deploy['files'].items():
            require((key=='fixed.json' or re.fullmatch('weights/[a-z0-9-]+[.]safetensors',key))
                    and note['sha256']==sha((base/key).read_bytes())
                    and note['bytes']==(base/key).stat().st_size,'different model for inference')
    if (base/'split.json').is_file():
        split=feed(base/'split.json')
        require(all(not any(v[k] for k in ('index','source','semantic'))
                 for v in split['overlap'].values()),'parent overlap')
        for k,stats in split['dimensions'].items():
            rows=(feed(base/'paired-transfer.json.gz')['records'] if k=='paired'
                  else feed(base/(k+'.json.gz'))['records'] if k in ('transport','hybrid')
                  else data['datasets'][k]['records'])
            require(len(rows)==stats['parents'] and
                    len({h for r in rows for h in r['metrics']})==stats['distinct_aigs']
                    and stats['source_list']==sha(canonical(sorted(r['parent'] for r in rows))),
                    'split sample identity')
    print('transfer',summary['count'],'measurements',summary['implementations'],
          'RTL',repeat['results']['sources'],'checkpoints',len(evidence['checkpoints']))


def hashes(base):
    return {p.relative_to(base).as_posix():sha(p.read_bytes()) for p in sorted(base.rglob('*'))
            if p.is_file() and p!=base/'manifest.json'}


def sources():
    """Identify scripts and experiment protocols, independent of any Git history."""
    here=Path(__file__).resolve().parent
    return {p.name:sha(p.read_bytes()) for p in sorted(here.iterdir())
            if p.is_file() and (p.suffix in ('.py','.cpp','.sh')
                or p.name in ('Makefile','PROTOCOL.md','CROSSED.md','PAIRING.md','TRANSPORT.md','HYBRID.md',
                              'ASSIGNMENT.md','FACTORIAL.md','allowlist.json'))}


def verify(base):
    recorded=feed(base/'manifest.json')
    require(recorded['format']==1 and recorded['files']==hashes(base),'manifest mismatch')
    expected=feed(base/'sources.json')
    actual=sources()
    mismatch=sorted(k for k in expected.keys() | actual.keys() if actual.get(k)!=expected.get(k))
    require(not mismatch,'study files differ in '+', '.join(mismatch))
    inspect(base)
    print('study code',len(expected),'files match')
    print('manifest',sha((base/'manifest.json').read_bytes()))


def copy(b,path):
    if path.exists():
        require(path.read_bytes()==b,'destination differs')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(b)


def assemble(a):
    base=a.output
    require(not base.exists() or not any(base.iterdir()),'use a fresh output')
    require(not a.sweeps or a.processors,'a processor sweep requires its development receipt')
    source_files=sources()
    for label in ('protocol-v2.sha256','crossed.sha256','pairing.sha256','pair-trial.sha256','transport.sha256',
                  'hybrid.sha256','assignment.sha256','factorial.sha256'):
        checks=a.scratch/label
        if not checks.is_file():continue
        for line in checks.read_text().splitlines():
            digest,filename=line.split()
            require(digest==source_files[filename],'changed protocol file')
    copy(canonical(source_files)+b'\n',base/'sources.json')
    items=['summary/evidence.json.gz','summary/analysis.json','summary/toolchain.json',
           'ledger.json.gz']
    if (a.scratch/'crossed'/'crossed.json.gz').is_file():items.append('crossed/crossed.json.gz')
    if (a.scratch/'transport'/'transport.json.gz').is_file():items.append('transport/transport.json.gz')
    if (a.scratch/'hybrid'/'hybrid.json.gz').is_file():items.append('hybrid/hybrid.json.gz')
    if (a.scratch/'factorial'/'factorial.json.gz').is_file():items.append('factorial/factorial.json.gz')
    if (a.scratch/'singletons'/'singletons.json.gz').is_file():items.append('singletons/singletons.json.gz')
    if (a.scratch/'dense.json.gz').is_file():items.append('dense.json.gz')
    if (a.scratch/'deadlines.json.gz').is_file():items.append('deadlines.json.gz')
    if (a.scratch/'neighbours.json').is_file():items.append('neighbours.json')
    if (a.scratch/'basis-first.json').is_file() and a.processors:items.append('basis-first.json')
    if (a.scratch/'completion'/'assignment.json.gz').is_file():
        for key in ('original','hybrid','assignment','deadline-transfer'):
            name='completion/'+key+'.json.gz'
            feed(a.scratch/name)
            copy((a.scratch/name).read_bytes(),base/name)
        note='matched/alignment.json'
        feed(a.scratch/note)
        copy((a.scratch/note).read_bytes(),base/note)
        for path in sorted((a.scratch/'matched').glob('*.safetensors')):
            require(re.fullmatch('aligned-(joint|policy)-(5171|6513|3571)[.]safetensors',path.name),
                    'aligned filename')
            tensor(path.read_bytes())
            copy(path.read_bytes(),base/'matched'/path.name)
    if (a.scratch/'paired'/'paired-transfer.json.gz').is_file():
        items.extend(['paired/paired-transfer.json.gz','paired/paired-dense.json.gz'])
        for path in sorted((a.scratch/'switch').glob('*.safetensors')):
            require(re.fullmatch('[a-z0-9-]+[.]safetensors',path.name),'pairwise filename')
            tensor(path.read_bytes())
            copy(path.read_bytes(),base/'switch'/path.name)
    for label in ('account.json','interface.json','cleanroom.json','marginals.json','split.json','regrets.json'):
        if (a.scratch/label).is_file():items.append(label)
    if a.processors and (a.scratch/'amber-audits.json').is_file():items.append('amber-audits.json')
    if (a.scratch/'inference'/'manifest.json').is_file():
        from freeze_inference import verify as verify_adapter
        verify_adapter(a.scratch/'inference')
        copy((a.scratch/'inference'/'manifest.json').read_bytes(),base/'deployment.json')
    for item in items:
        src=a.scratch/item
        doc=feed(src)
        if not a.processors and src.name in ('interface.json','split.json','neighbours.json'):
            # A local run can collect development diagnostics before packing
            # a synthetic-only bundle. Keep only the synthetic parts.
            if src.name=='neighbours.json':
                for group in doc.values():group['development']={}
            else:
                doc.pop('processor',None)
                for field in ('replayed_batches','command_line'):
                    if field in doc:doc[field].pop('processor',None)
            if not doc:continue
            copy(canonical(doc)+b'\n',base/src.name)
        else:
            copy(src.read_bytes(),base/src.name)
    copy(canonical(remap_history(a.scratch))+b'\n',base/'remap.json')
    copy((a.scratch/'fixed.json').read_bytes(),base/'fixed.json')
    if (a.scratch/'example').is_dir():
        proxy={r['i']:r for r in feed(base/'evidence.json.gz')['records']}
        example(a.scratch/'example',proxy,feed(base/'remap.json'))
        for filename in ('reference.v','proposal.v','testbench.sv','specification.json'):
            copy((a.scratch/'example'/filename).read_bytes(),base/'example'/filename)
    for info in feed(base/'evidence.json.gz')['checkpoints'].values():
        name=info['name']
        require(re.fullmatch('[a-z0-9-]+[.]safetensors',name),'weight filename')
        b=(a.scratch/'final'/name).read_bytes()
        tensor(b)
        copy(b,base/'weights'/name)
    for k in a.processors:
        require(re.fullmatch('[a-z0-9-]+[.]json',k),'receipt filename')
        doc=feed(a.scratch/k)
        require(set(doc)==set('method source candidate top graph engine reference settings weights panel scores methods calls unique architecture trials repeated_physical_gain platform screen_cost'.split()),'numeric receipt schema')
        copy(canonical(doc)+b'\n',base/'development'/k)
    for k in a.sweeps:
        require(re.fullmatch('[a-z0-9-]+[.]json',k),'sweep filename')
        doc=feed(a.scratch/k)
        require(set(doc)-{'fitted'}=={'config','observations'} and
            all(len(v['methods'])==8 for v in doc['observations'].values()),'incomplete mapping sweep')
        copy(canonical(doc)+b'\n',base/'controls'/k)
    inspect(base)
    copy(canonical(dict(format=1,files=hashes(base)))+b'\n',base/'manifest.json')
    verify(base)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    q=sub.add_parser('pack')
    q.add_argument('scratch',type=Path)
    q.add_argument('output',type=Path)
    q.add_argument('--processors',nargs='*',default=[])
    q.add_argument('--sweeps',nargs='*',default=[])
    q=sub.add_parser('verify')
    q.add_argument('input',type=Path)
    a=p.parse_args()
    if a.task=='pack':assemble(a)
    else:verify(a.input)

