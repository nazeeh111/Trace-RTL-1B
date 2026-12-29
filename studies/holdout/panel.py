"""Pre-source registration and evaluation of the independent CPU cohort.

A registration can be computed from the models, published filenames and
the toolchain alone. Later enrollment of exact normalized inputs never
alters a method, a checkpoint or a budget. Use a dedicated process.
"""
from dispatch import (Path,HERE,STUDY,ARMS,check,digest,raw,sys,subprocess,patch,contextmanager,version,
          json,argparse,methods,models,tournament,rtl,aiger_adapter,Runner,from_paths,paths,
          ATTEMPTS,PROPOSAL_CPU,bounded,cpu,CONTRACT,BUDGET)
from plans import WORDS
from methods import match,encode,verify,resynthesis,torch
import optimize as frontend
import route_panel as layout
import measure
from audit import unrestricted
from contextlib import nullcontext
import time


# References, compact coding models, editor, preceding policies and analytic
# searches. The underlying source and recipe of each are frozen separately.
PARENT=('compiler','fixed','structural','trace','int8','unchanged','compact',
        'q25','q35','editor','int8v2','plan8','classic')
PRIMARY=('construct','fixedword','compactword','breadth','readout','routedoff','reroute',
         'originalff','analyticpair','priorpair','isolate','nophysics','permuteprice')
SECONDARY=('sweeppair','coldstart','common','local3','localbase','localflip','localprior','localanalytic')
NAMES=tuple(WORDS)+PRIMARY+PARENT+SECONDARY
ROSTER='d1129da1062955ab108f051eef9328d47da9791ebb278ecc438f8684bb6236b1'
PLAN=HERE/'frozen.json'


def read(path):return json.loads(path.read_bytes())
def pretty(obj):return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'


def registration():
    sources={k:digest((HERE/k).read_bytes()) for k in ('subjects.json','cohort.py','families.py','panel.py','recovery.py','enrollment.py','previous.json')}
    check(sources['subjects.json']==ROSTER,'subject list')
    for f in ('cpu/fingerprint.py','cpu/prior.json','cpu/lock.json','cpu-cases.json',
              'parameter-cases.json','independent/cases.json','independent/eligibility.json',
              'independent/additional.json','invent/parents46.json.gz','microcode/banks52.json.gz'):
        sources[f]=digest((STUDY/f).read_bytes())
    check(ATTEMPTS==3 and PROPOSAL_CPU==180 and BUDGET['beam']==3 and
          CONTRACT=='nangate45-2ns-binary-combinational','tool contract')
    check(set(WORDS)|set(PRIMARY+SECONDARY)==set(ARMS) and len(NAMES)==len(set(NAMES)) and
          set(PARENT)<=set(methods.ARMS),'names')
    runtime=match.environment()
    return digest(encode(dict(engine=version(),methods=methods.stamp(),sources=sources,arms=NAMES,
             platform=layout.FILES,tools=runtime,slots=ATTEMPTS,proposal=PROPOSAL_CPU,
             schedule=methods.BASE,contract=CONTRACT)))


class Programs:
    def __init__(self,a,names):
        check(len(set(names))==len(names) and set(names)<=set(NAMES),'method selection')
        prior=[k for k in names if k in PARENT]
        self.parent=methods.build(a,prior)
        self.plans=dict(self.parent.plans)
        self.meta=dict(self.parent.meta)
        self.new={}
        where=from_paths(a)
        upstream=verify()['identity']
        identifier=registration()
        for k in names:
            if k not in prior:
                child=Runner((k,where))
                self.new[k]=child
                self.meta[k]=child.meta
                options=[rtl.config(child.assets,j,32,3,7,'analytic',True) for j in range(3)]
                self.plans[k]=[dict(cfg,trial=k,upstream=upstream) for cfg in options]
            for cfg in self.plans[k]:cfg['processor_study']=identifier

    def prepare(self,cfg):
        k=cfg['trial']
        check(encode(cfg) in [encode(v) for v in self.plans[k]],'unregistered settings')
        if k in self.new:return self.new[k].prepare(cfg)
        return self.parent.prepare(cfg)

    def propose(self,cfg,module,top,history):
        k=cfg['trial']
        # The upstream dispatcher checks exact membership as well. Read
        # the original typed config, since JSON represents tuples as lists.
        idx=len(history)
        item=self.plans[k][idx]
        check(encode(item)==encode(cfg),'unregistered step')
        if k in self.new:return Runner.propose.__wrapped__(self.new[k],item,module,top,history)
        return tournament.Programs.propose.__wrapped__(self.parent,item,module,top,history)


Programs.propose=bounded.guard(Programs.propose,cpu,PROPOSAL_CPU)


def load_plan(a,names):
    suite=Programs(a,names)
    dry=bool(a.practice)
    if dry:check(a.plan.resolve()!=PLAN.resolve(),'practice plan must stay separate')
    else:check(a.plan.resolve()==PLAN.resolve(),'unexpected plan')
    if a.register:
        check(not a.input and not a.out and not a.only and not a.references_only and
                (dry or tuple(names)==NAMES),'register without any inputs')
        data=pretty(suite.plans)
        if not a.plan.is_file():
            with a.plan.open('xb') as f:f.write(data)
        check(data==a.plan.read_bytes(),'registration already exists')
    table=read(a.plan)
    check((dry or set(table)==set(NAMES)) and all(len(p)==3 for p in table.values()),'incomplete plan')
    identity=registration()
    check(all(r['processor_study']==identity for groups in table.values() for r in groups),'different code')
    for k in names:check(encode(suite.plans[k])==encode(table[k]),'changed policy '+k)
    return suite,table


def seal(plans):
    lock=verify()
    return dict(recipe=dict(lock['recipe'],plans=plans),identity='dev-'+digest(encode(plans)))


@contextmanager
def registered(data):
    # The legacy registry is untouched. Add only the exact byte hashes
    # and top names with a recorded, published combinational proof.
    inventory=HERE/'enrollment.json'
    pin=read(inventory)
    check(pin['roster']==ROSTER and pin['plan']==digest(PLAN.read_bytes()),'registration mismatch')
    for name in ('cases','eligibility','exclusions','sources','units','previous'):
        public=HERE/(name+'.json')
        check(not public.is_symlink() and digest(public.read_bytes())==pin[name],'changed cohort receipt')
    cases=read(HERE/'cases.json')
    evidence=read(HERE/'eligibility.json')
    rows=read(HERE/'subjects.json')
    check(len(evidence)==len(rows)==42 and len(cases)==read(HERE/'exclusions.json')['selected'],'cohort')
    check(cases==read(data/'cases.json') and evidence==read(data/'eligibility.json'),'local receipts')
    accepted={}
    for r,info in zip(rows,evidence,strict=True):
        check(info['stamp']['id']==r['id'] and info['stamp']['cohort']==ROSTER,'wrong subject')
        if 'reason' in info:continue
        proof=info['proof']
        boundary=info['boundary']
        src=(data/'inputs'/(r['id']+'.v')).read_bytes()
        check(proof['defined'] and proof['sat'] and digest(src)==proof['sha256']
             and info['checks']['defined'] and info['checks']['miter'],'unproved shell')
        check(boundary['unconditional'] and boundary['defined']
             and boundary['interface']==digest(raw(proof['interface']))
             and digest(unrestricted(src))==boundary['spec']
             and all(boundary['evidence'][k] for k in ('ordered','defined','miter')),
             'unproved source boundary')
        accepted[r['id']]=r['project'],r['category'],proof['top'],proof['sha256']
    check(len(accepted)==len(cases)==len({p['id'] for p in cases}),'missing qualification')
    for x in cases:
        check(accepted[x['id']]==(x['repository'],x['group'],x['top'],x['sha256']) and
                x['benchmark'] is True,'eligibility')
    authorized={(x['top'],x['sha256']) for x in cases}
    def selected(top,source):return (top,digest(source)) in authorized
    with patch.object(frontend,'trusted',selected):yield


def route(a,plans):
    check(a.platform and a.layouts and a.out and a.input and not a.references_only,'routing arguments')
    snapshot=seal(plans)
    stamp=digest(encode([snapshot['identity'],match.environment()]))
    for key,h in layout.FILES.items():
        check(layout.h(a.platform/key)==h,'platform')
    for design in match.manifest(a):
        layout.run_case(a.out,design,snapshot,a.arms,stamp,a.input,a.layouts,a.platform)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.practice:
        check(a.arms is not None or a.references_only,'specify practice subset')
    labels=[] if a.references_only else (a.arms or list(NAMES))
    check(not (a.references_only and a.arms),'references only')
    suite,plans=load_plan(a,labels)
    print('plan',digest(a.plan.read_bytes()),seal(plans)['identity'],round(cpu(),2),flush=True)
    if a.register or a.verify:return
    check(a.nangate45_2ns and a.out and a.input and not (a.existing and a.references_only),'arguments')
    if not a.practice:
        check(not a.cases,'use enrolled cases')
        a.cases=HERE/'cases.json'
    else:check(a.cases,'practice input')
    a.development=a.plan
    a.backbone=a.extra=None
    a.store_rtl=True
    a.arms=labels
    with (nullcontext() if a.practice else registered(a.input)),aiger_adapter.using():
        if a.layouts and not a.recovery:return route(a,plans)
        with methods.engines(),patch.object(models,'Models',lambda *args:suite),\
             patch.object(match,'describe',methods.describe),\
             patch.object(resynthesis,'propose',bounded.guard(resynthesis.propose,cpu,PROPOSAL_CPU)):
            if a.recovery:
                import recovery
                return recovery.run(a,suite,plans)
            match.evaluate(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    paths(p)
    for k in ('input','out','layouts','platform','cases','compact'):p.add_argument('--'+k,type=Path)
    p.add_argument('--plan',default=PLAN,type=Path)
    for k in ('arms','only'):p.add_argument('--'+k,nargs='+')
    for k in ('recovery','practice','register','verify','references-only','existing','nangate45-2ns'):
        p.add_argument('--'+k,action='store_true')
    run(p.parse_args())

