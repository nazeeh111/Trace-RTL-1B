"""Complete small truth-table components through the same isolated boundary."""
from craft import (insert,sha,none,package,check,raw,json,receive,sys,STUDY,
                   redirect_stdout,cpu,resource)


def controller(data,mode):
    folder=STUDY/'choicecontrol/completion/deploy'
    check(sha((folder/'lock.json').read_bytes())==data['weights'],'wrong control model')
    insert('choicecontrol/completion')
    from word_infer import WordWriter as ControlWriter
    from wirebench import lower
    module=data['module']
    # Limit before materializing truth tables.
    ni,no=[sum(len(v['bits']) for v in module['ports'].values() if v['direction']==direction)
            for direction in ('input','output')]
    if not (2<=ni<=8 and 1<=no<=16):return none('unsupported control shape')
    g,_=lower(module)
    check(g.n==ni and len(g.out)==no,'control port order')
    agent=ControlWriter(mode,folder)
    try:items=agent.candidates(g)
    except ValueError as e:
        if str(e)=='no nontrivial control':return none('trivial control')
        raise
    out=[]
    for j,(candidate,details) in enumerate(items):
        h=sha(candidate.binary())
        check(details['aig']==h,'control proposal changed')
        text=candidate.verilog(data['top'],module['ports'],recover=False).encode()
        trace=dict(program=sha(raw([mode,h])),candidate=h,graph=candidate.score(),
           seed_graphs=[g.score()],stats=dict(inputs=ni,outputs=no,**agent.stats),
           choices=dict(slot=j+1,arm=mode,weights=agent.weights,details=details))
        out.append(package(text,trace))
    return out or none('no alternate control')


if __name__=='__main__':
    t=cpu()
    data=receive(json.load(sys.stdin))
    with redirect_stdout(sys.stderr):out=controller(data,data['mode'])
    cost=cpu()-t
    for z in out:
        z['trace'].setdefault('stats',{}).update(constructor_cpu=cost,
              peak_kib=resource.getrusage(0).ru_maxrss,weight=data['weights'],kind='completion')
    print(raw(out).decode())
