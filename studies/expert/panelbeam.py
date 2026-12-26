"""Replay the last-use decoder on the original diagnostic regions only."""
from guidance import (code as guide,build,visits,Counter,sha,Path,check)
from policybeam import search,best
from unittest.mock import patch
import argparse
import transfer


def code():
    return sha(Path(__file__).read_bytes()+guide().encode())


def schedules(a):
    plans={}
    options={}
    for item in a.arms:
        label,spec=item.split('=',1)
        check(label.isalnum() and label not in options,'duplicate method')
        model,assets=build(spec)
        options[label]=dict(mode='frontier',weights=assets)
        for w in a.widths:
            plans[label+'-beam'+str(w)]=('frontier',model,
                          dict(width=w,extra=0,depth=transfer.f.DEPTH))
    return options,plans


def generate(tasks,mode,net,budget):
    requests=[(item[4].problem,min(budget['depth'],item[-1])) for item in tasks]
    before=visits(net)
    plans,counts,stats=search(requests,net,budget['width'],budget['extra'])
    answers=best(requests,plans)
    stats.update(routed=sum((visits(net)-before).values()))
    check(stats['expanded']==sum(counts) and len(answers)==len(tasks),'accounting')
    complete=stats.pop('solved')
    check(complete==sum(a is not None for a,v in answers),'different answers')
    # The shared evaluator aggregates costs over a complete block.
    return [(a,stats if i==0 else {}) for i,(a,v) in enumerate(answers)]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','cases','out'):p.add_argument(k,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--widths',type=int,nargs='+',choices=(1,4),default=[1,4])
    p.add_argument('--nangate45-2ns',action='store_true')
    p.add_argument('--until',type=int,default=0)
    p.set_defaults(identity='e1ff8934e8a08807a1c89606a6b98caeea071a24a9000d4c7282b025d3acc697',
                   cap=32768,fan=6,micros=500)
    args=p.parse_args()
    with patch.multiple(transfer,program_code=code,prepare=schedules,assembler=generate):
        transfer.run(args)

