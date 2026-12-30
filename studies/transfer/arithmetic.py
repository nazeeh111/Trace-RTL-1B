"""Check the saved synthetic arithmetic example or a new local reproduction."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'holdout/example.v'
SAMPLE=HERE/'results/arithmetic'
FILES=['report.json','result.v','proposal/report.json','recheck/report.json',
       *(f'proposal/attempts/attempt-{i}.json' for i in (1,2,3))]


def require(test,note):
    if not test:raise ValueError(note)


def digest(p):
    require(p.is_file() and not p.is_symlink(),p.name)
    return sha256(p.read_bytes()).hexdigest()


def test(where):
    def read(k):return json.loads((where/k).read_bytes())
    for name in FILES:require((where/name).resolve().is_relative_to(where.resolve()),name)
    header=read('report.json')
    one=read('proposal/report.json')
    two=read('recheck/report.json')
    src=digest(SOURCE)
    out=digest(where/'result.v')
    require(src!=out and header['accepted'] and header['scope']=='mapped' and
            header['initial_sha256']==digest(where/'proposal/report.json') and
            header['recheck_sha256']==digest(where/'recheck/report.json'),'delivery commitments')
    require(header['policy']['policies']==digest(HERE/'frozen.json') and
            header['policy']['protocol']==digest(HERE/'protocol.json') and
            header['policy']['name']=='assembled_posterior_routed','policy identity')
    require(one['best_of_eight'] and not one['require_route'] and not one['benchmark']
            and header['contract']==one['contract']=='nangate45-2ns-binary-combinational','scope')
    for rec in (header,one,two):
        require(rec['accepted'] and rec['source']==src and rec['top']=='ArithmeticExample'
            and rec['result']==out,'different example')
    refs=one['references']
    require(len(refs)==8 and all(v['valid'] and v['area']>0 and v['slack']>=0 for v in refs.values()),
            'incomplete example references')
    best=min(refs,key=lambda k:refs[k]['area'])
    first=one['first']
    result=one['best']
    require(best==one['comparator']==header['comparator'] and result==header['best']
            and first==header['first'],'unexpected comparator')
    base=refs[best]['area']
    submitted=[]
    for i in range(1,4):
        r=read(f'proposal/attempts/attempt-{i}.json')
        item=r['verification']
        require(r['status']=='checked' and r['index']==i and item['verified'] and item['source']==src
                  and item['slack']>=0 and item['area']>0,'attempt')
        submitted.append((item['area'],i,item['slack']))
    require(submitted[0]==(first['area'],1,first['slack']) and
          min(submitted)==(result['area'],result['selected'],result['slack']) and
          result['result']==out and result['area']<base,'search mismatch')
    mapped=1.-result['area']/base
    require(math.isclose(mapped,header['mapped_gain_vs_comparator']),'gain')
    candidates=set()
    for r in (one,two):
        e=r['evidence']
        require(e['accepted'] and e['independent']['eqy'] and e['independent']['simulation']['count']==4096,
               'independent verification')
        for section in ('check','independent'):
            v=e[section]
            require(v['sat'] and v['all_outputs_defined'] and v['verified'] and v['candidate']==out
                    and v['source']==src and v['interface']==one['evidence']['check']['interface'],'semantics')
            z=v['result_impl']
            require(z['cec'] and z['met'] and (z['area'],z['slack'])==(result['area'],result['slack']),
                    'implementation mismatch')
            candidates.add(z['sha'])
    require(len(candidates)==1,'inconsistent netlists')
    return dict(sha256=out,source=src,net=candidates.pop(),best_reference=base,attempts=submitted,
         first_gain=1.-first['area']/base,mapped_gain=mapped,proposal=one['proposal_cpu'],
         cpu=header['cpu_s'],gpu=one['tools']['gpu_seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',default=SAMPLE)
    args=p.parse_args()
    result=test(args.folder)
    print(json.dumps(result,sort_keys=True))
    if args.folder.resolve()!=SAMPLE.resolve():
        require(result['sha256']==test(SAMPLE)['sha256'],'expected the exact synthetic output')

