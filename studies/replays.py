"""Check independent clean-run receipts. Export hashes and measurements only."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'forge'/'evaluation'))
from proof import digest, same_impl, CONTRACT, LIB_SHA, MAPS
from physical import consistent
from lock import verify
from measure import require, read, hashed


def pair(record,src,candidate):
    require(record['accepted'],'unverified output')
    first,second=record['check'],record['independent']
    for item in first,second:
        require(item['sat'] and item['verified'] and item['eligible'] and
                item['all_outputs_defined'] and item['source']==src and
                item['candidate']==candidate and item['mapping']=='abc','inconsistent proof')
        a,b=item['original_impl'],item['result_impl']
        require(a['cec'] and b['cec'] and a['area']>b['area']>0 and
                a['met'] and b['met'] and min(a['slack'],b['slack'])>=0,'invalid implementation')
    require(first['interface']==second['interface'] and second['eqy']
            and second['simulation']['count']>0,'independent evidence')
    for k in ('original_impl','result_impl'):
        require(same_impl(first[k],second[k]),'changed mapping')
    def impl(row):
        return {k:row[k] for k in ('sha','area','slack','cec','met','synth_cpu','sta_cpu','cec_cpu')}
    return dict(source=src,candidate=candidate,interface=hashed(first['interface']),
                original=impl(second['original_impl']),result=impl(second['result_impl']),
                spec=second['spec'],sat=True,eqy=True,defined=True,simulation=second['simulation'],
                check_cpu=first['cpu'],independent_cpu=second['cpu'])


def routing(record):
    out={}
    evidence=record['evidence']
    strong=record['routed_comparator']
    require(strong['verified'],'routed comparator')
    for key,a,b in [('default',evidence['routing'],evidence['routing_replay']),
                    (strong['method'],strong['first'],strong['second'])]:
        require(consistent(a,b),'unrepeatable route')
        keys=('area','slack','extraction','routed.v','routed.def','mapped','side','density',
              'electrical_violations','violations','cec','meets','verified','cpu')
        out[key]={k:{n:row[n] for n in keys} for k,row in b.items()}
        out[key]['saved']=1.-b['candidate']['area']/b['original']['area']
    require(out['default']['candidate']['mapped']==out[strong['method']]['candidate']['mapped'],
            'different candidates')
    return out


def receipt(a):
    frozen=verify()
    one=read(a.run/'report.json')
    two=read(a.replay/'report.json')
    h=one['source']
    y=digest((a.run/'result.v').read_bytes())
    require(one['accepted'] and two['accepted'] and one['source']==two['source']
            and one['result']==two['result']==y==digest((a.replay/'result.v').read_bytes()),
            'result mismatch')
    require(one['top']==two['top'] and one['library']==LIB_SHA and one['best_of_eight']
            and one['contract']==CONTRACT and one['frozen']==frozen['identity'],'different task')
    index=next(r for r in read(REPO/'studies'/'cpu-cases.json') if r['sha256']==h)
    require(one['top']==index['top'],'top mismatch')
    root=a.panel/index['id']
    refs=one['references']
    require(set(refs)==set(MAPS),'comparison incomplete')
    for k,info in refs.items():
        ref=read(root/'references'/(k+'.json'))
        require(ref['verified'] and ref['source']==h and all(
            ref[j]==info[j] for j in ('valid','area','slack')),'reference changed')
    baseline=min(v['area'] for v in refs.values() if v['valid'])
    portable=dict(design=index['id'],source=h,top=one['top'],result=y,contract=CONTRACT,
                  library=LIB_SHA,program=one['program'],frozen=one['frozen'],checkout=a.revision,
                  toolchain=one['tools'],references=refs,comparator=one['comparator'],
                  gain=one['gain_vs_comparator'],first=one['first'],best=one['best'],
                  independently_replayed=True)
    require(refs[one['comparator']]['area']==baseline and one['best']['area']<baseline and
            abs(1.-one['best']['area']/baseline-portable['gain'])<1.e-9,'invalid saving')
    for label,report in [('run',one),('replay',two)]:
        row=pair(report['evidence'],h,y)
        require(row['result']['area']==one['best']['area'] and
                row['result']['slack']==one['best']['slack'],'outcome mismatch')
        if one['require_route']:row['routing']=routing(report)
        row.update(cpu=report['cpu'],wall=report['wall'])
        portable[label]=row
    if one['require_route']:
        for k in portable['run']['routing']:
            for target in ('original','candidate'):
                left,right=[portable[v]['routing'][k][target] for v in ('run','replay')]
                require(all(left[s]==right[s] for s in left if s!='cpu'),'inconsistent full route')
    portable['controls']={}
    for name in ('trace','int8','fixed','compact','shuffle','off'):
        picked=read(root/name/'result.json')
        best=picked['best']
        summary=dict(first=picked['first'],best=best)
        if best['accepted']:
            attempt=read(root/name/('attempt-%d.json'%best['selected']))
            require(attempt['candidate']==best['result'] and attempt['accepted'],'unverified control')
            summary['proof']=pair(attempt['verification']['evidence'],h,best['result'])
        portable['controls'][name]=summary
    require(portable['controls'][one['program']]['best']==one['best'],'disagrees with panel')
    return portable


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','replay','panel','output'):p.add_argument(k,type=Path)
    p.add_argument('--revision',required=True)
    args=p.parse_args()
    require(len(args.revision)==40 and set(args.revision)<=set('0123456789abcdef'),'checkout')
    result=receipt(args)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(result['design'],result['gain'],result['result'])
