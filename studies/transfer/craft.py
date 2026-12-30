"""Run one pre-registered constructor on a sanitized combinational graph.

No caller paths, source names, execution commands, netlists or scores of
other policies are passed to the constructor. The only adaptive features
are earlier own-program receipts, reduced to the valid mapped metrics.
The owning parent always checks the complete proposed module separately.
"""
from pathlib import Path
from handoff import serialize,receive,boundary
from hashlib import sha256
from contextlib import redirect_stdout
import base64
import json
import os
import time
import sys
import resource

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent


def sha(data):return sha256(data).hexdigest()


def raw(data):return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def check(ok,note):
    if not ok:raise ValueError(note)


def cpu():return sum(sum(resource.getrusage(which)[:2]) for which in (0,-1))


def insert(name):sys.path.insert(0,str(STUDY/name))


def package(text,trace):
    check(text is None or type(text) is bytes,'RTL representation')
    return dict(trace=trace,rtl=base64.b64encode(text).decode() if text else None)


def none(reason):return [package(None,dict(error=reason))]


def recover(data):
    insert('holdout')
    from word_worker import target,torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return target(data['top'],data['module'])


def carry(data,mode,kind):
    site=recover(data)
    if not site:return none('no complete word')
    rec,taps,proof=site
    s=rec.subject
    width=len(s.primary.word.c.result)
    values=tuple(x.rule for x in s.modes)
    if width not in (12,16,24,32) or not 2<=len(values)<=512 or len(values)&(len(values)-1):
        return none('unsupported carry shape')
    insert('intervals')
    from portable_writer import Constructor
    folder=STUDY/'intervals'/('writer-'+kind)
    check(sha((folder/'writer.json').read_bytes())==data['weights'],'wrong carry model')
    engine=Constructor(folder)
    check(engine.kind==kind,'wrong carry program')
    result=engine.propose(values,width,assigned=0)
    from collect_spans import cell,rebuild
    from collect_blocks import choices
    from block_moves import Prefix
    from cpu_scan import complete,verify,rtl
    if kind=='grouped':cells=[b for tag,b in choices(values,width,engine.lib)]
    else:cells=[cell(values,width,engine.lib,'free',i)[0] for i in range(3)]
    out=[]
    for j,entry in enumerate(result.plan['offers'][mode]):
        b=cells[entry['cell'] if kind=='grouped' else entry['encoding']]
        tree=rebuild(width,entry['tree']) if 'tree' in entry else Prefix(tuple(entry['jump']))
        check(b.encoding==entry['encoding'] and sha(b.graph(width,tree).binary())==entry['graph'],
              'incorrect tree decoding')
        g,shared=complete(rec,taps,b,tree,'reverse')
        evidence=verify(s,g)
        info=dict(width=width,modes=len(values),taps=int(bool(taps)),
                  normalizations=proof.get('rewrites',0),verified=evidence,
                  outputs_shared=len(shared),costs=result.charges)
        trace=dict(program=sha(raw([mode,entry])),candidate=sha(g.binary()),graph=g.score(),
                   seed_graphs=[s.g.score()],stats=info,choices=dict(slot=j+1,kind=kind,
                   arm=mode,seal=result.plan['seal'],cell=entry['graph'],encoding=entry['encoding']))
        out.append(package(rtl(s,g),trace))
    return out


def alternatives(data,mode):
    folder=Path(data['store'])
    check(sha((folder/'manifest.json').read_bytes())==data['weights'],'wrong alternative model')
    insert('whole')
    insert('challenger')
    from freeze_inference import load,verify
    from alu_choices import Site,library,torch
    from basis_control import BasisFirst
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    site=recover(data)
    if not site:return none('no complete word')
    rec,taps,proof=site
    if mode=='basis_first':
        verify(folder)
        agent=BasisFirst()
    else:agent=load(folder,mode)
    context=data['history']
    def callback(text,trace):
        i=trace['choices']['slot']-1
        if i>=len(context):return None
        last=context[i]
        return {'area':last['area'],'slack':last['slack']} if 'area' in last and 'slack' in last else None
    items=agent.submit(Site.recovered(rec,taps),library(),report=callback if agent.active else None,
                       normalizations=proof.get('rewrites',0))
    if agent.active:
        check(len(context)<len(items) and all(
          items[j][1]['program']==row['program'] for j,row in enumerate(context)),'history mismatch')
        items=[items[len(context)]]
    else:check(not context,'unexpected history')
    return [package(text,trace) for text,trace in items]


def controller(data,mode):
    folder=Path(data['store'])
    check(sha((folder/'lock.json').read_bytes())==data['weights'],'wrong control model')
    insert('choicecontrol')
    from infer import ControlWriter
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
           seed_graphs=[g.score()],stats=dict(inputs=ni,outputs=no),
           choices=dict(slot=j+1,arm=mode,weights=agent.weights))
        out.append(package(text,trace))
    return out or none('no alternate control')


def run(data):
    t=cpu()
    kind,mode=data['kind'],data['mode']
    if kind in ('grouped','delayed'):out=carry(data,mode,kind)
    elif kind=='panel':out=alternatives(data,mode)
    elif kind=='control':out=controller(data,mode)
    else:raise ValueError('unrecognized constructor')
    check(1<=len(out)<=3,'proposal slots')
    duration=cpu()-t
    for item in out:
        item['trace'].setdefault('stats',{}).update(constructor_cpu=duration,
                peak_kib=resource.getrusage(0).ru_maxrss,weight=data['weights'],kind=kind)
    return out


if __name__=='__main__':
    message=receive(json.load(sys.stdin))
    with redirect_stdout(sys.stderr):reply=run(message)
    print(raw(reply).decode())
