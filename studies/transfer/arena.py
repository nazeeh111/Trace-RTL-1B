"""Run the registered processor panel in a fresh, isolated process."""
from protocol import (settings,options,verify,read,body,check,digest,raw,pretty,PLAN,REGISTER,
           PRIMARY,NAMES,panel,sample,HERE,STUDY,Path,argparse,torch)
from contextlib import contextmanager
from unittest.mock import patch
from practice import launch


@contextmanager
def registered(data,stamp):
    # Narrow the legacy trust function to exactly the qualified bytes.
    # Input operations remain fully defined and unconditional.
    lock=read(HERE/'enrollment.json')
    check(lock['plan']==body(PLAN) and lock['roster']==sample.PIN and
          lock['frontend']==stamp['cohort']['frontend'],'different screening')
    cases,decisions,exclusions,sources,units=[
        read(HERE/(k+'.json')) for k in ('cases','eligibility','exclusions','sources','units')]
    for k in ('cases','eligibility','exclusions','sources','units'):
        check(body(HERE/(k+'.json'))==lock[k],'changed enrollment '+k)
    check(cases==read(data/'cases.json') and decisions==read(data/'eligibility.json') and
           exclusions==read(data/'exclusions.json'),'wrong reconstruction')
    roster=sample.verify()
    check(len(decisions)==len(roster)==exclusions['subjects']==71 and
            len(cases)==exclusions['selected']==len({r['id'] for r in cases}),'eligibility counts')
    allow=[]
    for subject,event in zip(roster,decisions,strict=True):
        identifier=subject['id']
        t=event['stamp']
        check(t['id']==identifier and t['cohort']==sample.PIN and t['frontend']==lock['frontend'],
              'unregistered processor')
        if 'reason' in event:
            check(bool(event['reason']),'unexplained exclusion')
            continue
        p=event['proof']
        b=event['boundary']
        receipt=event['checks']
        file='inputs/'+identifier+'.v'
        path=data/file
        check(path.resolve().is_relative_to(data.resolve()) and body(path)==p['sha256']
           and p['sat'] and p['defined'] and receipt['defined'] and receipt['miter'],
           'proof missing')
        check(b['unconditional'] and b['defined'] and b['interface']==digest(raw(p['interface']))
           and all(b['evidence'][k] for k in ('ordered','defined','miter'))
           and b['spec']==digest(panel.unrestricted(path.read_bytes())),'boundary mismatch')
        origin=subject['project']
        unit=units[identifier]
        check(p['top']==unit['top'] and 'exclude' not in unit,'changed top')
        allow.append(dict(id=identifier,group=subject['category'],repository=origin,
              family=unit.get('family',origin),benchmark=True,file=file,
              source_sha256=sources[origin]['files'][subject['file']],
              **{k:p[k] for k in ('top','sha256','input_bits','output_bits','aig_and')}))
    check(allow==cases,'case metadata does not match qualification')
    authorized={(x['top'],x['sha256']) for x in allow}
    check(len(authorized)==len(cases),'duplicate processor')
    def selected(top,source):return (top,digest(source)) in authorized
    with patch.object(panel.frontend,'trusted',selected):yield


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(a.input and a.out and (a.arms or a.references_only),'experiment inputs')
    names=a.arms or ['control_learned']
    suite,table,info=verify(a,names)
    a.cases=HERE/'cases.json'
    a.development=PLAN
    if a.only:
        check(len(a.only)==len(set(a.only)) and set(a.only)<={v['id'] for v in read(a.cases)},
              'ineligible selection')
    return launch(a,suite,table,registered(a.input,info))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    options(p)
    run(p.parse_args())
