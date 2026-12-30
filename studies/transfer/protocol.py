"""Freeze a processor experiment without opening any candidate source.

A recipe never depends on the existence, eligibility, area, timing or
contents of a prospective processor. Each candidate process is charged
for its own suggestions. The verifier and the implementation contract
are shared. This module must be importable without a processor checkout.
"""
from pathlib import Path
import sys,json,os,subprocess
import roster as sample
from contest import (check,digest,read,body,public,encode,raw,pretty,torch,panel,methods,
            PROPOSAL_CPU,HERE,STUDY,match,internal,competitors)
from trace_controls import Systems as Writers,roster,OPTIONS as COMPLETIONS
from flights import recipes as junctions
from practice import settings,argparse

ROOT=STUDY.parent
PLAN=HERE/'frozen.json'
REGISTER=HERE/'protocol.json'
SOURCE=HERE/'closure.txt'
OLD='2cbf1090f77452506803dfed81e04a664aa52ce2519b9b780f9f4d1404f2ecf4'
BINARY='67568429d4b6912bf7e7a3ae12efeface9e4942967f0dc2ec4d5b95a998ba4de'

# Conventional, unchanged, compact and coding baselines all get the same
# number of external proposals. Additional constructors isolate separate
# mechanisms. Inapplicable methods abstain or take their frozen fallback.
PRIMARY='assembled_posterior_routed'
COMPETITORS=('abc_direct','abc_partition','strongword','strongsearch','assembled_conventional',
             'respond','unchanged','compact','int8v2','q25','q35','editor')
CONTROLS=('sparse4','sparse4_previous','sparse4_only_cuts','sparse4_only_net','sparse4_cuts',
          'sparse4_off','sparse4_scramble','sparse4_shift','sparse4_imitate',
          'sparse4_counter','sparse4_mapping','sparse4_blind',
          'assembled_classical_routed','assembled_posterior_mapped','assembled_posterior_shuffle',
          'assembled_imitation_routed','assembled_predecessor_routed',
          'assembled_policy','assembled_hand','assembled_wide')
SPECIFIC=(
    'control_learned','control_wide','control_hand','control_scramble','control_nearest',
    'word_policy','word_joint_adapt','word_scramble_adapt','word_hardware','word_kernel',
    'word_basis_first','word_linear','word_joint','word_shuffle','word_fixed',
    'group_actor','group_analytic','group_mirror','group_shuffled','group_structural','group_grid',
    'group_portfolio_set','group_portfolio_unary','delay_delayed','delay_myopic','delay_structural',
    'delay_shuffle','delay_cold','delay_direct','delay_price','delay_means',
    'delay_fixed_myopic','delay_fixed_delayed')
OTHER=('sparse4_only','sparse4_random','sparse4_linear','sparse4_bag','sparse4_default',
       'assembled_posterior_scale','assembled_direct_routed','assembled_delayed','assembled_grouped',
       'assembled_joint_adapt','assembled_scramble_adapt','assembled_basis_first','assembled_kernel',
       'assembled_linear','nolearn','blindresponse','compactword','structural','classic','compiler',
       'smallresponse','fixed','fixedword','whole','direct','localanalytic','breadth','int8','trace')
WRITERS=tuple('cell_'+k for k in (
   'posterior_routed','posterior_mapped','posterior_shuffle','posterior_absolute','posterior_remap',
   'posterior_scale','posterior_timing','posterior_first','posterior_size',
   'imitation_routed','classical_routed','classical_scale','predecessor_routed',
   'direct_routed','delta_routed','best_routed','prices_only_routed','symbolic_routed',
   'raw_routed','no_evidence_routed','shuffled_routed','blind_routed','flip_routed','uniform_routed',
   'train88A_routed','train88B_routed','train88C_routed','train88D_routed','train88E_routed','train88F_routed'))
NEW=tuple(junctions())+tuple(prefix+name for prefix in ('completion_','assembled_completion_')
                              for name in COMPLETIONS)
NAMES=(PRIMARY,)+COMPETITORS+CONTROLS+SPECIFIC+OTHER+WRITERS+NEW


def closure():
    # Input manifests of the new panel do not exist when we freeze.
    # Retain the earlier source locks as transitive dependencies.
    names=SOURCE.read_text().splitlines()
    check(names==sorted(set(names)) and len(names)>100,'empty or ambiguous source closure')
    locations={p:ROOT/p for p in names}
    check(all(x.resolve()==x and ROOT in x.parents for x in locations.values()),'path traversal')
    check(all('studies/transfer/'+k in names for k in
       ['protocol.py','arena.py','intake.py','roster.py','subjects.json','writers.py',
        'complete_worker.py','trace_controls.py','flight.py','flights.py','fusion_plan.py',
        'movement.py','contest.py','continuation.py','practice.py','handoff.py','repeated.py']),
        'incomplete registration')
    return {k:body(path) for k,path in locations.items()}


def independent():
    records={}
    for kind,name in [('panel','challenger/allowlist.json'),('control','choicecontrol/results/inference.json'),
                      ('completion','choicecontrol/completion/inference.json'),
                      ('delayed','intervals/allow-delayed.json'),('grouped','intervals/allow-grouped.json')]:
        f=STUDY/name
        entries=read(f)
        have=entries.get('source',entries.get('files'))
        for rel,desc in have.items():
            path=ROOT/rel
            expect=desc if isinstance(desc,str) else desc['sha256']
            check(path.resolve()==path and ROOT in path.parents and body(path)==expect,
                 'changed constructor '+rel)
        records[kind]=dict(files=len(have),digest=body(f))
    return records


def cohort():
    check(len(sample.verify())==71,'wrong cohort')
    r=subprocess.check_output([sys.executable,str(HERE/'intake.py'),'--check'],text=True)
    pin,frontend,n=r.strip().splitlines()[-1].split()
    check(pin==sample.PIN and len(frontend)==64 and int(n)>0,'intake')
    return dict(roster=pin,frontend=frontend,prior=int(n))


def objectives():
    return dict(primary=PRIMARY,competitors=COMPETITORS,ablation=CONTROLS,
       optional=SPECIFIC+OTHER+WRITERS+NEW,first='slot one only',search='up to three, including first',
       population='34 primary processor paths in manifest order with exclusions scored zero',
       additional='31 additional processor paths grouped by repository and then by family',
       diagnostics='4 lineage paths and 2 GPU paths, separate',
       reduction='100 times one minus accepted divided by original, else zero',
       reference='registered ABC and best feasible of the eight registered mapping recipes',
       evidence='two independent mappings, equivalence, routed timing, electrical and DRC checks',
       routing='candidate and unchanged RTL, two independent native repair runs, same square and virtual timing',
       uncertainty='paired cluster resampling of processor families, 10000 draws',
       attribution='report incomplete arms separately and disclose negative controls',
       cpu='charge construction and verification separately, no paid GPU',
       projection='all arms receive identical ordered ports with internal x filled by zero for proposal only')


def record():
    parent=body(panel.PLAN)
    check(parent==OLD and panel.registration()==read(panel.PLAN)['respond'][0]['processor_study'],
          'previous experiment changed')
    check(PROPOSAL_CPU==180 and panel.ATTEMPTS==3 and panel.CONTRACT=='nangate45-2ns-binary-combinational',
          'changed verification budget')
    check(set(NAMES)<=set(roster()) and len(set(NAMES))==len(NAMES),'invalid constructor registry')
    return public(dict(version=1,cohort=cohort(),sources=closure(),allowlists=independent(),
          parent=parent,contract=panel.CONTRACT,placement=panel.layout.FILES,
          tools=match.environment(),extra_synthesis=dict(build=BINARY,commands=competitors.config()),
          budget=dict(cpu=PROPOSAL_CPU,attempts=panel.ATTEMPTS,previous=panel.BUDGET),
          outcomes=objectives()))


def materialize(conditions,names,a):
    arms=roster()
    check(names and len(set(names))==len(names) and set(names)<=set(NAMES),'selection')
    suite=Writers(a,{k:arms[k] for k in names})
    if suite.abc:check(suite.tools['sha256']==BINARY,'ABC build')
    if 'panel' in suite.stores:
        origin=read(STUDY/'challenger/allowlist.json')['assets']
        for path,h in origin.items():
            check(body(a.panel_weights/path)==h,'unregistered panel checkpoint')
    return suite,suite.seal(digest(encode(conditions)))


def preserve(path,data):
    if not path.exists():
        with path.open('xb') as f:f.write(pretty(data))
    check(not path.is_symlink() and path.read_bytes()==pretty(data),'changed '+path.name)


def verify(settings,names):
    value=record()
    check(read(REGISTER)==value and body(REGISTER)==digest(pretty(value)),'different engine')
    suite,own=materialize(value,names,settings)
    lock=read(PLAN)
    check(set(NAMES)==set(lock) and body(PLAN)==digest(pretty(lock)),'published registration')
    engine=digest(encode(value))
    check(all(len(g)==3 and all(p['transfer']==engine and p['trial']==k for p in g)
              for k,g in lock.items()),'incomplete table')
    for k in names:check(own[k]==lock[k],'changed recipe '+k)
    return suite,lock,value


def options(p):
    settings(p)
    p.add_argument('--material',type=Path)


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(not any([a.input,a.out,a.only,a.references_only,a.layouts,a.existing]),'registration has no inputs')
    if a.inventory:
        check(not (a.register or a.arms),'inventory mode')
        result=record()
        print('inputs',result['cohort'],len(result['sources']),result['allowlists'],digest(encode(result)))
        return
    if a.register:
        check(not a.arms and not a.practice,'full registration')
        info=record()
        suite,table=materialize(info,NAMES,a)
        preserve(REGISTER,info)
        preserve(PLAN,table)
    if a.practice:
        check(a.arms,'mock requires methods')
        info=record()
        suite,own=materialize(info,a.arms,a)
        print('practice',len(own),digest(encode(own)),flush=True)
        return
    suite,lock,info=verify(a,a.arms or NAMES)
    print('checked',len(lock),body(REGISTER),body(PLAN),panel.seal(lock)['identity'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    options(parser)
    for k in ('register','practice','inventory'):parser.add_argument('--'+k,action='store_true')
    main(parser.parse_args())
