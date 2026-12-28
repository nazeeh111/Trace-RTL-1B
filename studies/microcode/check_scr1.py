"""Bind the selected CPU demonstration to its proofs and public weights.

Only hashes, signed-off test outcomes and costs are archived. For an
independent rebuild, use reproduce_scr1.sh with reconstructed inputs.
The two postselected comparisons are outside the frozen CPU panel.
"""
from pathlib import Path
import argparse,hashlib,json,math

HERE=Path(__file__).resolve().parent
TOP='scr1_pipe_ialu'
WEIGHTS=HERE.parent/'weave/results/val50joint/int8.safetensors'
BASE=HERE/'results/scr1'
CANDIDATES={'learned':('rotation/scr52hi','map.high3.bk'),
            'fixed':('weave/scr50first','steady.greedy.0.linear.mux.solo')}


def check(x,reason):
    if not x:raise ValueError(reason)


def sha(b):return hashlib.sha256(b).hexdigest()


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def record(name,file,install):
    dest=BASE/(name+'.json')
    f=file or dest
    check(not f.is_symlink(),'unexpected link')
    d=json.loads(f.read_bytes())
    b=raw(d)
    check(b'/home/' not in b and b'/tmp/' not in b and b'module ' not in b,'paths or RTL in records')
    if install:
        BASE.mkdir(exist_ok=True,parents=True)
        if dest.exists():check(raw(json.loads(dest.read_bytes()))==b,'changed record')
        else:dest.write_bytes(b+b'\n')
    return d


def proof(v,source,candidate):
    check(v['source']==source and v['candidate']==candidate and v['top']==TOP,'binding')
    check(all(v[k] is True for k in ('all_outputs_defined','canonical','verified','eligible',
                                    'eqy','sat')) and not v['timing_rescue'],'proof or eligibility')
    check(v['simulation']['count']>0,'simulation')
    metrics=[]
    for k in ('original_impl','result_impl'):
        q=v[k]
        check(q['met'] and q['cec'] and q['area']>0 and q['slack']>=0,'pre-layout')
        metrics.append((q['sha'],q['area'],q['slack']))
    return metrics


def audit(root=None,install=False):
    src=json.loads((HERE.parent/'cpu-cases.json').read_bytes())
    source=next(v['sha256'] for v in src if v['id']==TOP)
    cli,replay=[record(n,root/'microcode'/k/'report.json' if root else None,install)
                  for n,k in (('optimizer','cliscr52'),('replay','rescr52'))]
    check(cli['models']['constructor']['sha']==sha(WEIGHTS.read_bytes()),'weights')
    check(cli['best_of_eight'] and len(cli['references'])==8 and cli['requested_attempts']==1,'budget')
    valid=[v['area'] for v in cli['references'].values() if v['valid'] and v['slack']>=0]
    check(min(valid)==cli['references'][cli['comparator']]['area'],'baseline')
    out=cli['result']
    bound=None
    for q in cli,replay:
        check(q['accepted'] and q['source']==source and q['result']==out,'acceptance or identity')
        e=q['evidence']
        check(e['accepted'] and e['check']['verified'] and e['check']['candidate']==out,'first pass')
        v=proof(e['independent'],source,out)
        if bound is None:bound=v
        check(bound==v,'changed implementation')
    check(cli['first']==cli['best'] and cli['best']['area']==bound[1][1] and
        bound[0][1]==min(valid) and bound[1][1]<min(valid) and
        math.isclose(cli['gain_vs_comparator'],1.-bound[1][1]/min(valid)),'mapped benefit')
    print('mapped',bound[0][1:],bound[1][1:],out,flush=True)
    result={'rtl':out,'mapping':bound}
    common=None
    for label,(folder,tag) in CANDIDATES.items():
        pair=[]
        totals=0.
        for i in range(2):
            path=root/folder/TOP/tag/'abc'/(str(i)+'.json') if root else None
            q=record(label+'-'+str(i),path,install)
            meta=q['meta']
            check(q['done'] and meta['interface']==TOP and meta['source']==source and
                  meta['reference']=='abc' and meta['side']==80 and meta['program']['tag']==tag,'layout')
            check(sha(raw(q['original']))==meta['reuse'][i],'baseline reuse')
            check(meta['program']['candidate']==meta['candidate'],'proposal hash')
            plan=proof(q['proof'],source,meta['candidate'])
            if label=='learned':check(meta['candidate']==out and plan==bound,'different candidate')
            both=[]
            for j,k in enumerate(('original','candidate')):
                u=q[k]
                check(u['top']==TOP and u['mapped']==plan[j][0] and u['side']==80 and
                      u['verified'] and u['cec'] and u['meets'] and u['area']>0 and
                      u['slack']>=0 and u['electrical_violations']==u['violations']==0,'layout checks')
                both.append((u['area'],u['slack'],u['routed.v'],u['routed.def']))
            if common is None:common=(meta['setup'],meta['reuse'])
            check(common==(meta['setup'],meta['reuse']),'different platform or reference')
            if i==0:
                budget='extra52hi' if label=='learned' else 'extra52fixed'
                extra=record(label+'-placement',root/'microcode'/(budget+'.json') if root else None,install)
                check(extra['matches'] and extra['placement_slack']==q['candidate']['placement_slack']
                      and extra['config']['proof']==sha(raw(q)),'unbound placement snapshots')
                stages=extra['stages']
                check(stages['clean']['area']==plan[1][1] and stages['placed']['area']==both[1][0],
                      'wrong cost accounting')
                result[label+'-stages']={s:[v['area'],v['buffers'],v['counts']] for s,v in stages.items()}
            pair.append((plan,both,meta['candidate']))
            totals+=q['proof']['cpu']+q['candidate']['cpu']
        check(pair[0]==pair[1],'different repeats')
        result[label]=pair[0]
        print(label,'post-route',*[r[:2] for r in pair[0][1]],'audit + candidate CPU',round(totals,3))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    for k in ('export','compare'):g.add_argument('--'+k,type=Path)
    a=p.parse_args()
    saved=audit(a.export,bool(a.export))
    if a.compare:check(saved==audit(a.compare),'reproduction changed')
    print('OK')
