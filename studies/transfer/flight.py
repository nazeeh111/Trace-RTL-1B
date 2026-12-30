"""Run the joint movement and arithmetic writer in the proposal process."""
from craft import (recover,package,none,insert,json,receive,redirect_stdout,raw,check,cpu,
                     sys,Path,sha)
from fusion_plan import Options


def propose(data):
    insert('holdout')
    import word_worker
    from overflow import extend
    # The physical-cost dependency needs invent.native, not holdout.native.
    # Isolate that binding in this worker before loading the graph estimator.
    insert('invent')
    import native
    check(Path(native.__file__).resolve()==Path(__file__).resolve().parents[1]/'invent/native.py',
          'incorrect timing backend')
    insert('junction')
    t=cpu()
    with extend():
        site=recover(data)
        if site is None:items=none('no complete word')
        else:
            from compose_cells import construct
            plan=Options(**data['policy'])
            group=construct(site,plan,Path(data['store']),data['weights'])
            items=([package(text,trace) for text,trace in group] if group
                   else none('unsupported word shape'))
    elapsed=cpu()-t
    check(len(items) in (1,3),'wrong number of submissions')
    for item in items:
        item['trace'].setdefault('stats',{}).update(constructor_cpu=elapsed,weight=data['weights'],
                 kind='junction')
    return items


if __name__=='__main__':
    request=receive(json.load(sys.stdin))
    with redirect_stdout(sys.stderr):items=propose(request)
    print(raw(items).decode())

