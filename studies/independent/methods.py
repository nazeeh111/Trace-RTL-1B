"""Bind the new comparison before collecting any independent source file.

A run constructs only the requested policies. All result records use the
same complete plan identity, including when resuming on another worker.
Keep benchmark outputs private until filtered for public receipts.
"""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import sys
import time
from types import SimpleNamespace
from contextlib import contextmanager

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'steering'))
import compose_rtl as composition
from compose_rtl import (schedule,gate,ROOT,Runner as BaseRunner,check,code,ATTEMPTS,PROPOSAL_CPU,
                         cpu,tournament,bounded,digest)
from tournament import models,resynthesis,match,verify,encode,torch


# Use an immutable handle to the original dispatcher. During construction
# the afterstate method must call into this sparse runtime exactly once.
_runtime=SimpleNamespace(build=composition.fast_policy.build,code=composition.fast_policy.code)
with composition.private_modules():
    sys.path.insert(0,str(STUDY/'continuation'))
    import value_trial
    sys.path.insert(0,str(STUDY/'schedule'))
    import enhance

DATA=STUDY/'continuation'/'results'
ACTOR='fitjoint757'
CONTROLS={
    'path':('learn',ACTOR),
    'path8':('quantized',ACTOR),
    'noprior':('disable',ACTOR),
    'placebo':('shuffle',ACTOR),
    'shufflefeatures':('swap',ACTOR),
    'forecast':('heuristic',ACTOR),
    'imitation':('learn','fitteacher757'),
    'combined':('learn','fitcombined757'),
    'earlypath':('learn','compact33'),
    'randomtarget':('learn','fitpermute757'),
    'firstmove':('analytic',ACTOR)
}


ORDER={
    'plan':('trained','path','learned'),
    'noplansparse':('trained','noprior','learned'),
    'badplan':('trained','placebo','learned'),
    'teachplan':('trained','imitation','learned'),
    'altplan':('analytic','path','learned'),
    'flatplan':('trained','path','cell'),
    'prunedplan':('trained','path','no_growth'),
    'plan8':('trained','path8','learned'),
    'quickplan':('trained','direct','learned'),
    'fixedplan':('analytic','contract','cell'),
    'staticplan':('analytic','contract','consume')
}


class Runner(BaseRunner):
    def __init__(self,expr):
        self.priority=None
        if expr.startswith('order:'):
            _,self.priority,expr=expr.split(':',2)
        super().__init__(expr)
        if self.priority:
            self.assets['enumerate']=enhance.config(self.priority)

    def decode(self,requests,model,*,beam,limit,extra):
        plans,counts=super().decode(requests,model,beam=beam,limit=limit,extra=extra)
        if self.priority:
            check(self.assets['enumerate']==enhance.config(self.priority),'enumeration changed')
            self.stats.update(enhance.augment(self.policy,self.priority,requests,plans))
        return plans,counts


def policy(name):
    keep=str(DATA/'largercost29'/'best.safetensors')
    if name=='direct':return 'joint@'+keep
    if name not in CONTROLS:return gate(name)
    mode,folder=CONTROLS[name]
    net=str(DATA/folder/('int8.safetensors' if mode=='quantized' else 'best.safetensors'))
    base=gate('conditional').split('@',1)[1]
    return '@'.join(['after-'+mode,base,keep,net])


@contextmanager
def engines():
    with patch.object(tournament,'Runner',Runner),\
         patch.object(value_trial,'runtime',_runtime),\
         patch.object(composition.fast_policy,'build',value_trial.build):
        yield


# Same host, local proposal sites, retained paths and gate limits for
# every row of the factorial study. No new training on the test CPU families.
CROSS={
    **{key:('trained',key) for key in (*CONTROLS,'direct')},
    'v2':('trained','conditional'),
    'int8v2':('trained','quantized'),
    'misroute':('trained','permuted'),
    'disabled':('trained','disabled'),
    'previous':('trained','switch'),
    'trunk':('trained','conditioned'),
    'retention':('trained','joint'),
    'blend':('trained','blended'),
    'plainpath':('analytic','path'),
    'wordcontrol':('analytic','conditional'),
    'shuffledwords':('shuffled','conditional'),
    'nowords':('none','conditional'),
    'downhill':('monotone','conditional'),
    'shuffleall':('shuffled','permuted'),
    'classic':('analytic','contract'),
    'spectral':('analytic','support'),
    'gatecontrol':('trained','contract')
}
ORIGINAL=('compiler','fixed','structural','trace','int8','unchanged','compact','q25','q35','editor')
ARMS=tuple(CROSS)+tuple(ORDER)+ORIGINAL
BASE=dict(slots=3,sites=32,beam=3,limit=7)
LINK=HERE/'plan.json'


def expression(arm):
    if arm in ORDER:
        mode,prior,rank=ORDER[arm]
        return 'order:'+rank+':'+schedule(mode,policy(prior),ROOT)
    mode,prior=CROSS[arm]
    return schedule(mode,policy(prior),ROOT)


def specification(arm):
    if arm in ORIGINAL:return arm+'=frozen:'+arm
    return arm+'=analytic:full:'+expression(arm)


def stamp():
    # Bind every source of the research decoder and the roster. The
    # upstream source and all upstream weights have a separate freeze.
    paths=[Path(__file__),HERE/'roster.json',STUDY/'bounded.py',STUDY/'Makefile']
    for part in ('expert','steering','continuation'):
        paths+=sorted(p for p in (STUDY/part).iterdir() if p.suffix in ('.py','.cpp'))
    paths+=[STUDY/'schedule'/k for k in ('enhance.py','precedence.py','ordered.cpp','Makefile')]
    source={str(p.relative_to(STUDY)):digest(p.read_bytes()) for p in paths}
    return digest(encode(dict(manifest=source,algorithm=code(),arms=ARMS,settings=BASE,
                              clock=PROPOSAL_CPU,slots=ATTEMPTS)))


def build(a,names):
    spec=argparse.Namespace(compact=a.compact,methods=[specification(n) for n in names],**BASE)
    with engines():
        suite=tournament.Programs(spec)
    version=stamp()
    for entries in suite.plans.values():
        for item in entries:item['registered']=version
    return suite


def describe(trace):
    entry=original_describe(trace)
    if 'word_generation' in trace:
        stats=trace['word_generation']
        entry['words']={k:stats[k] for k in ('cap','selected','seen','unique','reused','seconds')}
        regions=stats['regions']
        entry['words'].update(lanes=sum(x['lanes'] for x in regions),
                             rises=sum(x['actions']['trajectory']['increases'] for x in regions),
                             proposals={x['label']:x['inserted'] for x in stats['offers']})
    return entry


original_describe=match.describe


def bind(a,labels):
    check(ATTEMPTS==BASE['slots'] and PROPOSAL_CPU==180.,'different lifetime')
    check(len(set(labels))==len(labels) and set(labels)<=set(ARMS),'unknown or repeated arm')
    suite=build(a,labels)
    if a.register:
        check(tuple(labels)==ARMS and a.input is None and a.cases is None,'register without inputs')
        payload=json.dumps(suite.plans,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
        if not a.plan.exists():
            with a.plan.open('xb') as f:f.write(payload)
        check(payload==a.plan.read_bytes(),'changed registration')
    data=a.plan.read_bytes()
    plans=json.loads(data)
    check(set(plans)==set(ARMS) and all(len(plan)==3 for plan in plans.values()),'incomplete registration')
    check(all(e['registered']==stamp_id for stamp_id in [stamp()] for group in plans.values() for e in group),
          'research source changed')
    check(all(encode(suite.plans[k])==encode(plans[k]) for k in labels),'changed selected policy')
    return suite,data


def run(a):
    tick=cpu()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names=[] if a.references_only else (a.arms or list(ARMS))
    check(not (a.references_only and a.arms),'references only')
    selected,content=bind(a,names)
    print('plan',digest(content),'run','dev-'+digest(encode(json.loads(content))),
          'load CPU',round(cpu()-tick,3),'arms',names,flush=True)
    if a.register or a.verify:return
    check(a.input is not None and a.cases is not None and a.out is not None and a.nangate45_2ns,'arguments')
    check(not (a.existing and a.references_only),'build references first')
    a.development=a.plan
    a.backbone=a.extra=None
    a.store_rtl=True
    a.arms=names
    # Programs.propose looks up the runner on its module at dispatch
    # time too. Keep the same implementation active during every call.
    with engines(),\
         patch.object(models,'Models',lambda *args:selected),patch.object(match,'describe',describe),\
         patch.object(resynthesis,'propose',bounded.guard(resynthesis.propose,cpu,PROPOSAL_CPU)):
        match.evaluate(a)
    print('process',cpu()-tick,time.monotonic()-wall,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('input','cases','out','compact'):p.add_argument('--'+f,type=Path)
    p.add_argument('--plan',type=Path,default=LINK)
    for f in ('only','arms'):p.add_argument('--'+f,nargs='+')
    for f in ('register','verify','nangate45-2ns','references-only','existing'):
        p.add_argument('--'+f,action='store_true')
    run(p.parse_args())
