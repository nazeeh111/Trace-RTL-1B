"""Make a portable, numeric development receipt after a repeated audit.

Exclude processor source, generated RTL, raw netlists, pin names, physical
files, test vectors, host paths and tool logs from the public record. An
explicit local RTL export is optional and always has a separate path.
"""
from processor_study import (Path,sha,raw,require,json,source,library,cpu,torch,argparse,
    select,best,write,code as source_code)
from variants import Basis,Factored,parse
from physical import consistent


def subset(v,keys):
    return {k:v[k] for k in keys if k in v}


def report(a):
    torch.set_num_threads(1)
    lib=library()
    doc=json.loads(a.screen.read_bytes())
    source_text,top,text,h,observed,proof=select(a.source,a.screen,a.policy,lib)
    cfg=doc['identity']
    require(cfg['instrument']=='rtl','requires RTL measurements')
    root=a.trials/a.source.stem/a.policy/a.reference
    trials=[json.loads((root/(str(i)+'.json')).read_bytes()) for i in (0,1)]
    candidate=sha(text)
    trial_reports=[]
    physical_setup=trials[0]['meta']['setup']
    for rec in trials:
        require(rec['meta']['setup']==physical_setup,'different physical configuration')
        q=rec['proof']
        history=rec['meta']['program']
        require(rec['done'] and q['source']==sha(source_text) and q['candidate']==candidate
                 and q['top']==top.top and history['graph']==h and history['policy']==a.policy,
                 'wrong implementation')
        require(q['verified'] and q['eqy'] and q['sat'] and q['all_outputs_defined']
                 and q['simulation'] and q['original_impl']['cec'] and q['result_impl']['cec'],
                 'missing independent verification')
        require(all(observed[k]==q['result_impl'][k] for k in ('area','slack','sha')),'screen mismatch')
        require([j['graph'] for j in history['history']]==doc['nominated'][a.policy],
                 'different architecture choices')
        require(history['screen']==cfg['panel'] and history['source']==sha(source_text)
                and history['candidate']==candidate,'program panel changed')
        for label,weights in history['model'].items():
            require(cfg['weights'][label]==weights,'model changed')
        for j in history['history']:
            old=doc['measured'][j['graph']]
            require(j['rtl']==doc['proofs'][j['graph']]['rtl'] and
                    all(old[k]==j['implementation'][k] for k in ('area','slack','sha')),
                    'prior measurement changed')
        record=subset(q,('verified','sat','eqy','all_outputs_defined','timing_rescue','eligible','mapping',
                        'canonical','proof','spec'))
        record['simulation']=subset(q['simulation'],('count','digest','exhaustive','seed'))
        record['audit_seconds']=subset(q,('cpu','wall'))
        record['replay_engine']=history['code']
        record['eqy_allowance']=history['eqy_allowance']
        for name in ('original_impl','result_impl'):
            record[name]=subset(q[name],('area','slack','sha','met','cec'))
        for name in ('candidate','original'):
            if name in rec:
                record['routed_'+name]=subset(rec[name],('area','slack','verified','cec','meets',
                   'density','side','input','repair','reload_buffers','targeted','violations',
                   'electrical_violations','placement_slack','mapped','routed.v','routed.def','extraction',
                   'cpu','wall'))
        trial_reports.append(record)
    methods={}
    for k,ids in doc['nominated'].items():
        winner=best(doc['measured'],ids)
        require(winner==doc['winners'][k] and len(ids)==3,'budget')
        methods[k]=dict(choices=ids,winner=winner)
    observed_graphs={}
    for j,v in doc['measured'].items():
        observed_graphs[j]=dict(subset(v,('area','slack','sha')),score=doc['proofs'][j]['score'],
                       program=doc['plans'][j],rtl=doc['proofs'][j]['rtl'])
    architecture={}
    q=parse(doc['plans'][h]['cell'])
    if isinstance(q,Basis):
        _,_,_,field=source(a.source,lib,cfg['options'])
        if 'feed' in doc['plans'][h]:vals=field.site.d.specification(False)
        else:vals=field.site.values
        basis=Factored.construct(vals,q)
        architecture=dict(covered_bases=basis.explored,selected_masks=list(basis.terms))
    repeated=all('candidate' in v and 'original' in v for v in trials) and consistent(*trials)
    record=dict(method=a.policy,source=sha(source_text),candidate=candidate,top=top.top,graph=h,
       engine=source_code(),reference=a.reference,settings=cfg['options'],weights=cfg['weights'],
       panel=cfg['panel'],scores=cfg['scores'],methods=methods,calls=observed_graphs,unique=doc['nodes'],
       platform=physical_setup,screen_cost=dict(cpu=doc['cpu'],setup_cpu=doc['setup'],peak_kib=doc['peak']),
       architecture=architecture,trials=trial_reports,repeated_physical_gain=repeated)
    write(a.output,record)
    print('verified',h,architecture,'physical',repeated,flush=True)
    if a.rtl:
        require(a.rtl.suffix=='.v' and a.rtl.resolve()!=a.source.resolve(),'invalid local export')
        if a.rtl.exists():require(a.rtl.read_bytes()==text,'different local candidate')
        else:
            with a.rtl.open('xb') as f:f.write(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','screen','trials','output'):p.add_argument(name,type=Path)
    p.add_argument('--policy',required=True)
    p.add_argument('--reference',default='abc')
    p.add_argument('--rtl',type=Path)
    report(p.parse_args())

