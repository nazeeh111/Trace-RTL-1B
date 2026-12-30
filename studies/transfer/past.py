"""Exercise preregistration hardware on earlier, already exposed designs."""
from practice import (torch,read,panel,check,digest,pretty,HERE,settings,argparse,
           launch,match,aiger_adapter,Path)
from flights import roster,Flights


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(a.input and a.arms and a.only and a.out,'practice only')
    a.cases=panel.HERE/'cases.json'
    bank=roster()
    arms={k:bank[k] for k in a.arms}
    a.out.mkdir(exist_ok=True,parents=True)
    system=Flights(a,arms)
    h=digest(b'previous sample only'+b''.join((HERE/k).read_bytes() for k in
          ('contest.py','writers.py','practice.py','past.py','repeated.py','craft.py',
           'continuation.py','handoff.py','emitter.py','overflow.py','movement.py','flight.py','flights.py','fusion_plan.py','../junction/compose_cells.py',
           '../junction/transplant.py','../junction/refactor.py','../junction/fracture.py',
           '../junction/operators.py','../junction/intersections.py')))
    spec=system.seal(h)
    a.development=a.out/'past.json'
    if not a.development.exists():
        with a.development.open('xb') as f:f.write(pretty(spec))
    check(read(a.development)==spec,'different recipe')
    return launch(a,system,spec,panel.registered(a.input))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument('--material',type=Path,required=True)
    run(p.parse_args())
