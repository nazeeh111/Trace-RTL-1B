"""Compare factual and forced suffixes when both were independently submitted.

This is a selected subset. A structural admission and both final rankings
must let a pair through. It provides examples and checks of mechanism,
while the all-parent endpoint measures the utility of the policy.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
from domain import checked,raw,sha


def good(metric):
    return bool(metric and metric.get('cec') and metric.get('area',0)>0.
                and 0.<=metric.get('slack',-1.)<=2.)


def compare(folder,arms):
    sealed = json.loads((folder/'lock.json').read_bytes())
    summary = json.loads((folder/'summary.json').read_bytes())
    blob = gzip.decompress((folder/'receipts.json.gz').read_bytes())
    checked(sha(blob)==summary['receipts'] and sha(raw(sealed))==summary['protocol'],
            'changed receipt or lock')
    archive = json.loads(blob)
    checked(sealed==archive['cfg'],'mismatched lock')
    selected = arms or [tag for tag,q in sealed['recipes'].items() if q.get('kind')=='single']
    out = {tag:Counter() for tag in selected}
    pairs = {tag:[] for tag in selected}
    for r in archive['rows']:
        card = r['card']
        name = card['family']+'-'+str(card['index'])
        submitted = defaultdict(list)
        for tag,arm in r['arms'].items():
            for i,x in enumerate(arm['proposals'],1):
                if not x.get('error') and 'trace' in x:
                    submitted[x['aig']].append((tag,i,x))
        for tag in selected:
            checked(sealed['recipes'][tag].get('kind')=='single','single edit required')
            counts = out[tag]
            for slot,x in enumerate(r['arms'][tag]['proposals'],1):
                counts['submitted'] += 1
                if 'error' in x:
                    counts['failed'] += 1
                    continue
                if 'questions' not in x:
                    continue
                counts['questions'] += 1
                q, = x['questions']
                if not q['applied']:
                    checked(x['aig']==x['reference'],'lost factual walk')
                    continue
                s = x['switch']
                t = q['step']
                changed = bool(s['delta'])
                checked(q['aig']==x['aig']!=x['reference'] and s['choice']==q['action']
                        and s['alternative']==q['reference'] and s['care']==q['care']
                        and x['trace'][t]==[q['target'],q['action']],'unverified branch')
                counts.update(admitted=1,changed_rows=changed)
                left = r['table'].get(x['reference'])
                right = r['table'].get(x['aig'])
                if not (good(left) and good(right)):
                    continue
                counts['both_mapped'] += 1
                prior = x['trace'][:t]+[[q['target'],q['reference']]]
                factual = [(k,j) for k,j,ref in submitted[x['reference']]
                           if ref['id']==x['id'] and ref['trace'][:t+1]==prior]
                if not factual:
                    continue
                saving = left['area']-right['area']
                counts.update(both_prefix_checked=1,wins=saving>0,losses=saving<0,
                              ties=saving==0,area_delta=saving,different_hidden_value=changed)
                act = q.get('activation')
                distinct = None
                if act:
                    distinct = ((act['fixed_target'],act['fixed_action'])!=
                                (q['target'],q['action']))
                    counts.update(question_changed=distinct,
                                  question_and_value_changed=distinct and changed)
                k,j = min(factual)
                pairs[tag].append(dict(origin=name,slot=slot,style=x['id'],step=t,
                                       factual_arm=k,factual_slot=j,factual_area=left['area'],
                                       forced_area=right['area'],different_question=distinct,
                                       changed_rows=s['delta'].bit_count()))
    return dict(protocol=summary['protocol'],receipts=summary['receipts'],counts=out,pairs=pairs)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--arms',nargs='+')
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    report = compare(args.results,args.arms)
    if args.out:
        args.out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report['counts'],sort_keys=True,indent=2))
