"""Check consistency of the public, source-free follow-up receipt.

For an actual RTL proof rerun circuit_bus.py and the two physical flows
on the pinned checkout. This script can only audit recorded evidence.
"""
from pathlib import Path
import json
import hashlib
import ast
import math
import copy

HERE=Path(__file__).resolve().parent
DEST=HERE/'results'
PLATFORM=HERE.parents[1]/'forge'/'physical.py'
FILES=next(ast.literal_eval(node.value) for node in ast.parse(PLATFORM.read_text()).body
           if isinstance(node,ast.Assign) and node.targets[0].id=='FILES')


def check(cond,message):
    if not cond:raise ValueError(message)


def digest(buffer):return hashlib.sha256(buffer).hexdigest()


def stamp(x):
    return digest(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def compare(p,r,t,a,b,u):
    tag=r['result']
    source=r['source']
    top=r['top']
    plan=r['models']['steering']
    model=digest((DEST/'check/int8.safetensors').read_bytes())
    check(p['script']==digest((HERE.parent/'route_followup.py').read_bytes()),'physical driver')
    check(plan['model']==model and plan['precision']=='int8' and plan['method']=='choice' and
          p['proposal']==stamp(r) and p['design']['sha256']==source and p['design']['top']==top and
          r['contract']=='nangate45-2ns-binary-combinational','protocol')
    check(p['choice']==r['best']==r['first'] and r['accepted'] and r['best_of_eight'] and
          t['source']==source and t['candidate']==tag==r['best']['result'] and
          t['parameters']['frontier']==plan and t['accepted'] and
          r['requested_attempts']==t['index']==1,'different proposal')
    check(a['name']=='axial' and b['name']=='choice' and
          a['context']['input']==b['context']['input'] and b['context']['config']['model']==model and
          a['graph']==t['trace']['candidate']==b['graph'] and
          a['mapping']==b['mapping'] and a['cec'] and b['cec'],'attribution')
    refs=r['references']
    strong=min((v['area'],k) for k,v in refs.items() if v['valid'] and v['slack']>=0)[1]
    check(len(refs)==8 and r['comparator']==p['comparator']==strong!='abc','reference choice')
    key=p['verification']['check']['spec']
    io=p['verification']['check']['interface']
    mapped={}
    def impl(name,row):
        check(row['cec'] and row['met'] and row['slack']>=0 and row['area']>0,'implementation failed')
        ref=r['best'] if name==tag else refs[name]
        check((row['area'],row['slack'])==(ref['area'],ref['slack']) and
              mapped.setdefault(name,row['sha'])==row['sha'],'different netlist')
    check(u['source']==source and u['top']==top and u['result']==tag and u['accepted'],'separate replay')
    for v in (p['verification'],r['evidence'],u['evidence']):
        check(v['accepted'],'independent proof missing')
        for step in ('check','independent'):
            x=v[step]
            check((x['verified'] and x['sat'] and x['all_outputs_defined'] and x['eligible']) and
                  (x['source'],x['top'],x['spec'],x['candidate'],x['interface'])==(source,top,key,tag,io),
                  'incomplete proof')
            if step=='independent':
                check(x['eqy'] and x['simulation']['count']>=4096,'simulation or EQY')
            impl('abc',x['original_impl'])
            impl(tag,x['result_impl'])
    ref=p['reference']
    check(ref['verified'] and ref['valid'] and ref['source']==source and ref['mapping']==strong,'reference')
    for idx in ('first','second'):
        row=ref[idx]
        check(row['defined'] and row['sat'] is (idx=='second') and row['spec']==key and row['interface']==io,'reference proof')
        impl(strong,row['impl'])
    check(r['best']['area']<refs[strong]['area'] and
          r['gain_vs_comparator']==1-r['best']['area']/refs[strong]['area'],'mapped gain')
    check(p['verified'] and p['reason']=='verified' and not p['hardware_measurement'] and
          set(p['routes'])==set(mapped),'bad coverage')
    price={}
    total=0.
    for name,seq in p['routes'].items():
        label='candidate' if name==tag else 'original'
        check(len(seq)==2,'missing recheck')
        for j,row in enumerate(seq):
            y=row['record']
            expected=stamp([p['execution'],source,top,key,mapped[name],label,p['side'],name,j,FILES])
            check(row['key']==expected and
                  (y['top'],y['source'],y['spec'],y['mapped'],y['side'],y['input'])==
                  (top,source,key,mapped[name],p['side'],label),'routing request')
            check(y['density']==.4 and y['repair'] and y['targeted']=='guarded' and y['verified'] and
                  y['meets'] and y['cec'] and y['electrical_violations']==y['violations']==0 and
                  y['area']>0 and y['slack']>=0 and y['cpu']>0,'route failed')
            for k in ('area','slack','extraction','routed.v','routed.def','reload_buffers',
                      'sizing_sha','tie_pins','placement_slack'):
                check(y[k]==seq[0]['record'][k],'nonreproducible routing')
            total+=y['cpu']
            price[name]=y['area']
    check(math.isclose(total,p['route_cpu']) and p['gpu_seconds']==0,'cost')
    for metric,baseline in [('default','abc'),('portfolio',strong)]:
        check(p[metric]['verified'] and p[metric]['saving']==1-price[tag]/price[baseline]>0,'routed gain')
    check(p['saving']==p['portfolio']['saving'],'summary')
    return dict(areas=price,total=total,neural_increment=0,source=source)


def test():
    records=[json.loads((DEST/'shifter'/(name+'.json')).read_bytes())
             for name in ('physical','local','first','axial','choice','replay')]
    print(compare(*records))
    tests=[(0,['verification','independent','eqy']),(0,['reference','first','defined']),
           (0,['routes','abc',1,'record','slack']),(0,['portfolio','saving']),
           (1,['accepted']),(2,['candidate']),(3,['graph']),(4,['mapping']),(5,['accepted'])]
    for j,path in tests:
        changed=copy.deepcopy(records)
        obj=changed[j]
        for k in path[:-1]:obj=obj[k]
        obj[path[-1]]=False
        try:compare(*changed)
        except ValueError:continue
        raise ValueError('corruption accepted')
    print('corruptions rejected',len(tests))


if __name__=='__main__':test()
