"""Interface and verification regression using only already exposed CPUs."""
from contest import (Path,panel,check,read,System,internal,paths,torch,pretty,match,models,
                     methods,cpu,digest,patch,argparse,PROPOSAL_CPU,resynthesis,aiger_adapter,
                     bounded,HERE)
from repeated import layouts


def describe(trace):
    result=methods.describe(trace)
    result.update({k:trace[k] for k in ('method_id','dispatch','x_slots') if k in trace})
    return result


def settings(p):
    paths(p)
    for k in ('input','out','layouts','platform','compact','extensions','critic','panel-weights','abc'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--only',nargs='+')
    p.add_argument('--arms',nargs='+')
    for k in ('references-only','existing','debug','nangate45-2ns'):
        p.add_argument('--'+k,action='store_true')


def launch(a,system,table,allowed):
    a.backbone=a.extra=None
    a.store_rtl=True
    check(a.nangate45_2ns and a.input and a.out and a.cases and
          not (a.references_only and (a.arms or a.existing or a.layouts)),'call contract')
    if a.layouts:check(a.existing and a.platform and a.arms,'routing')
    print('plan',digest(a.development.read_bytes()),panel.seal(table)['identity'],a.arms,flush=True)
    with allowed,aiger_adapter.using():
        if a.layouts:return layouts(a,table)
        with methods.engines(),patch.object(models,'Models',lambda *args:system),\
             patch.object(match,'describe',describe),\
             patch.object(resynthesis,'propose',bounded.guard(resynthesis.propose,cpu,PROPOSAL_CPU)):
            match.evaluate(a)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(a.input and a.arms and a.out and a.only,'old panel required')
    a.cases=panel.HERE/'cases.json'
    keys={k:internal()[k] for k in a.arms}
    a.out.mkdir(exist_ok=True,parents=True)
    a.development=a.out/'practice.json'
    system=System(a,keys)
    h=digest(b'practice'+b''.join((HERE/name).read_bytes() for name in
                ('contest.py','practice.py','repeated.py','craft.py','continuation.py','handoff.py')))
    table=system.seal(h)
    if not a.development.exists():
        with a.development.open('xb') as f:f.write(pretty(table))
    check(read(a.development)==table,'practice changed')
    launch(a,system,table,panel.registered(a.input))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    run(p.parse_args())
