"""Apply the independent policies unchanged under a separate AIG export check.

The original plan, source, outputs and report denominator are immutable.
Only inputs with a specaig error on the original default recipe qualify.
"""
from pathlib import Path
import argparse
import json
from unittest.mock import patch
from contextlib import contextmanager
import methods as m
import aiger_adapter as bridge
from methods import check,encode,digest,HERE,match

PATH=HERE/'sensitivity.json'
FROZEN='3e6679c910c24a705fc5b4209de96d9a43803a03bd2e212a3454640d40796908'
PROGRAM=m.build


def derive():
    data=m.LINK.read_bytes()
    check(digest(data)==FROZEN,'wrong parent')
    plans=json.loads(data)
    check(set(plans)==set(m.ARMS),'different arms')
    version=digest(encode([FROZEN,bridge.signature(),digest(Path(__file__).read_bytes())]))
    for entries in plans.values():
        for item in entries:
            check('checker' not in item,'unexpected derived plan')
            item['checker']=version
    return plans


def validated():
    plans=derive()
    check(encode(plans)==encode(json.loads(PATH.read_bytes())),'changed derived plan')
    return plans


def build(a,names):
    runner=PROGRAM(a,names)
    parent=json.loads(m.LINK.read_bytes())
    target=derive()
    for key in names:
        check(encode(runner.plans[key])==encode(parent[key]),'changed optimizer')
        for cfg,locked in zip(runner.plans[key],target[key],strict=True):
            cfg['checker']=locked['checker']
    return runner


def eligible(folder,design):
    src=json.loads(m.LINK.read_bytes())
    stamp=digest(encode(['dev-'+digest(encode(src)),match.environment()]))
    key=digest(encode([stamp,match.summary(design)]))
    record=folder/design['id']/'references'/'abc.json'
    rec=json.loads(record.read_bytes())
    check(rec['request']==digest(encode([key,'abc'])) and rec['mapping']=='abc'
          and rec['source']==design['sha256'] and rec['top']==design['top'],'wrong parent record')
    return not rec['verified'] and not rec['valid'] and rec['reason']=='ValueError specaig failed'


@contextmanager
def use():
    with patch.object(m,'build',build),bridge.using():
        yield


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('input','cases','out','compact','primary'):p.add_argument('--'+f,type=Path)
    for f in ('only','arms'):p.add_argument('--'+f,nargs='+')
    for f in ('register','verify','nangate45-2ns','references-only','existing'):
        p.add_argument('--'+f,action='store_true')
    a=p.parse_args()
    a.plan=PATH
    if not a.register:validated()
    if not (a.register or a.verify):
        check(a.primary is not None and a.out.resolve()!=a.primary.resolve(),'separate results required')
        check(a.cases.read_bytes()==(HERE/'cases.json').read_bytes(),'changed panel')
        rows=match.manifest(a)
        check(rows and all(eligible(a.primary,d) for d in rows),'ineligible retry')
    with use():m.run(a)
    validated()


if __name__=='__main__':main()
