"""Check a routed V3 result and its replay, releasing only numeric evidence.

Use --create with both private build directories to verify the actual
mapped netlists, parasitics and implementation outputs. Offline replay
of the numeric certificate checks the decision, not the netlists. The
full independent command must run again to prove the design itself.
"""
from pathlib import Path
import json,hashlib,math,re,argparse
HERE=Path(__file__).resolve().parent
LIB='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
MAPS=('abc','area','choices','relaxed','explore','map','fast','twice')
CONTRACT='nangate45-2ns-binary-combinational'


def require(test,text):
    if not test:raise ValueError(text)


def sha(b):return hashlib.sha256(b).hexdigest()
def hashed(f):return sha(f.read_bytes())
def read(f):return json.loads(f.read_bytes())
def stable(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
def only(x,names):return {k:x[k] for k in names.split()}
def fingerprint(x):return isinstance(x,str) and bool(re.fullmatch(r'[0-9a-f]{64}',x))


def rc(spef):
    # Match the upstream physical flow. Ignore only a single SPEF date.
    s,n=re.subn(rb'(?m)^\*DATE "[^"\r\n]*"\r?\n',b'',spef)
    require(n==1 and b'*D_NET ' in s,'SPEF')
    return sha(s)


def mapped(x):return only(x,'area slack cec met sha')


def verify_map(v):
    require(v['cec'] and fingerprint(v['sha']) and v['area']>0
            and math.isfinite(v['slack']) and v['slack']<=2.
            and v['met']==(v['slack']>=0),'implementation')


def route(folder,x):
    require(read(folder/'route.json')==x,'changed route')
    for name in ('routed.v','routed.spef','routed.def'):
        require(hashed(folder/name)==x[name],'changed '+name)
    require(rc((folder/'routed.spef').read_bytes())==x['extraction'] and
         hashed(folder/(x['input']+'_mapped.v'))==x['mapped'] and
         hashed(folder/'spec.v')==x['spec'] and not x.get('error'),'post-route digest')
    return only(x,'source spec input verified density side repair targeted meets cec mapped area slack '
             'electrical_violations violations placement_slack extraction routed.v routed.def')


def check_pair(root,info,which):
    doc=read(root/'report.json')
    src,dst=doc['source'],doc['result']
    require(src==info['sha256'] and doc['accepted'] and doc['top']==info['top'] and
            hashed(root/'result.v')==dst and src!=dst,'wrong return file')
    results=doc['evidence']
    require(results['accepted'],'unaccepted evidence')
    formal=[]
    for stage,path in [('check','check'),('independent','replay')]:
        q=results[stage]
        d=root/path
        require(q==read(d/'audit.json') and q['verified'] and q['eligible'] and
                q['source']==src and q['top']==info['top'] and
                q['spec']==hashed(d/'spec.v') and q['candidate']==hashed(d/'candidate.v')==dst,
                'miter record')
        for name,slot in [('original','original_impl'),('candidate','result_impl')]:
            require(hashed(d/(name+'_mapped.v'))==q[slot]['sha'],'mapper artifact')
        f=dict(spec=q['spec'],sat=q['sat'],defined=q['all_outputs_defined'],
             interface=sha(stable(q['interface'])),original=mapped(q['original_impl']),
             candidate=mapped(q['result_impl']))
        formal.append(f)
    require(formal[0]==formal[1],'nonreproducible mapping')
    second=results['independent']
    f=formal[0]
    f.update(eqy=second['eqy'],simulation=only(second['simulation'],'count seed digest'))
    prices={}
    for name in MAPS:
        ref=read(root/'references'/(name+'.json'))
        require(ref['verified'] and ref['source']==src and ref['top']==info['top'] and
                ref['contract']==CONTRACT and ref['library']==LIB and ref['mapping']==name,
                'wrong comparator')
        mapped_side=mapped(ref['first']['impl'])
        # The second pass adds a SAT check to the original mapped CEC.
        require(ref['second']['sat'] and ref['valid']==mapped_side['met'] and
                 all(mapped(ref[k]['impl'])==mapped_side and ref[k]['defined']
                     and ref[k]['spec']==f['spec'] and sha(stable(ref[k]['interface']))==f['interface']
                     for k in ('first','second')),'comparator repeat')
        prices[name]=mapped_side
    comparison=doc['routed_comparator']
    winner=comparison['method']
    require(comparison['verified'] and read(root/'strongest/comparison.json')==comparison,
            'missing strongest reference')
    layouts=[]
    observed=[]
    for which_impl,prefix,ordering in [('routing','','first'),('routing_replay','re','second')]:
        pair=results[which_impl]
        require(pair['candidate']==comparison[ordering]['candidate'],'different result')
        alt=root/'strongest'/'mapping'/ordering
        m=read(alt/'audit.json')
        require(m['verified'] and m['mapping']==winner and m['source']==src and m['spec']==f['spec'] and
            mapped(m['original_impl'])==prices[winner] and hashed(alt/'original_mapped.v')==prices[winner]['sha'],
            'different comparator')
        layout={side:route(root/(prefix+'route-'+side),pair[side]) for side in ('original','candidate')}
        layout['comparator']=route(root/'strongest'/ordering,comparison[ordering]['original'])
        layouts.append(layout)
        observed.append({k:v['routed.spef'] for k,v in {**pair,'comparator':comparison[ordering]['original']}.items()})
    require(layouts[0]==layouts[1],'nonreproducible layout')
    section=dict(source=src,result=dst,proof=f,baselines=prices,selected=winner,routed=layouts[0])
    process=dict(total_cpu=doc['cpu'],wall=doc['wall'],raw_spef=observed,report=hashed(root/'report.json'))
    if which==0:
        require(doc['require_route'] and doc['best_of_eight'] and doc['contract']==CONTRACT and
          doc['library']==LIB and doc['best']['result']==dst and doc['requested_attempts']==3 and
          not doc['tools']['gpu_seconds'] and doc['comparator']==winner,'wrong policy')
        process.update(first=doc['first']['accepted'],slot=doc['best']['selected'],
              proposal_cpu=doc['proposal_cpu'],verification_cpu=doc['verification_cpu'],
              models=sha(stable(doc['models'])),algorithm=doc['algorithm'],peak=doc['peak_kib'])
    else:require(doc['reason']=='verified replay','not a replay')
    return section,process


def verify(x,subject):
    require(x['id']==subject['id'] and x['library']==LIB and x['contract']==CONTRACT
      and x['entry']==hashed(HERE/'native.py') and x['enrollment']==hashed(HERE/'enrollment.json'),
      'changed subject or flow')
    s=x['common']
    require(s['source']==subject['sha256'] and s['source']!=s['result']
            and fingerprint(s['result']),'source/result')
    p=s['proof']
    require(p['sat'] and p['eqy'] and p['defined'] and p['simulation']['count']>0 and
        all(map(fingerprint,(p['spec'],p['interface'],p['simulation']['digest']))),'proof')
    baselines=s['baselines']
    require(set(baselines)==set(MAPS) and p['original']==baselines['abc'],'reference')
    impl=p['candidate']
    for r in [*baselines.values(),impl]:verify_map(r)
    best=baselines[s['selected']]
    require(best['area']==min(v['area'] for v in baselines.values() if v['met']) and best['met'] and
            impl['met'] and impl['area']<best['area'],'mapped screen')
    pairs=s['routed']
    for name,expected in [('original',p['original']),('candidate',impl),('comparator',best)]:
        r=pairs[name]
        require(r['verified'] and r['meets'] and r['cec'] and r['density']==.40 and
             0<=r['slack']<=2 and r['area']>0 and r['targeted'] is False and r['repair'] is True
             and r['electrical_violations']==r['violations']==0 and r['spec']==p['spec']
             and r['source']==s['source'] and r['input']==('candidate' if name=='candidate' else 'original')
             and r['mapped']==expected['sha'] and r['side']==pairs['original']['side'] and
             all(fingerprint(r[k]) for k in ('routed.v','routed.def','extraction')),'implementation')
    require(pairs['candidate']['area']<min(pairs[k]['area'] for k in ('original','comparator')),
            'no physical improvement')
    builds=x['executions']
    require(len(builds)==2 and builds[0]['report']!=builds[1]['report'] and
          1<=builds[0]['slot']<=3 and 0<=builds[0]['proposal_cpu']<=180 and
          all(v['total_cpu']>0 and v['wall']>0 and len(v['raw_spef'])==2 and
           all(set(q)==set(pairs) and all(map(fingerprint,q.values())) for q in v['raw_spef'])
             for v in builds),'execution records')
    return dict(versus_abc=1-pairs['candidate']['area']/pairs['original']['area'],
        versus_best_mapped=1-pairs['candidate']['area']/pairs['comparator']['area'],
        slack=pairs['candidate']['slack'],cpu=sum(v['total_cpu'] for v in builds))


def main(a):
    subject=next(r for r in read(HERE/'cases.json') if r['id']==a.key)
    if a.create:
        first,second=a.create
        require(first.resolve()!=second.resolve(),'same replay directory')
        s,b1=check_pair(first,subject,0)
        t,b2=check_pair(second,subject,1)
        require(t==s,'replay mismatch')
        x=dict(id=a.key,common=s,executions=[b1,b2],contract=CONTRACT,library=LIB,
                enrollment=hashed(HERE/'enrollment.json'),entry=hashed(HERE/'native.py'))
        verify(x,subject)
        if not a.output.exists():
            with a.output.open('xb') as f:f.write(json.dumps(x,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
        require(x==read(a.output),'different record')
    print(a.key,hashed(a.output),verify(read(a.output),subject))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key')
    parser.add_argument('output',type=Path)
    parser.add_argument('--create',nargs=2,type=Path)
    main(parser.parse_args())
