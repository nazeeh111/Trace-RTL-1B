"""Fresh optimization or replay of one already enrolled CPU block.

Rebuild the public enrollment first. Never grants benchmark privileges
to arbitrary Verilog. Detailed tool outputs and RTL stay local.
"""
from pathlib import Path
import argparse
import sys
import json
sys.path.insert(0,'studies/holdout')
import panel
import dispatch


def run(a):
    panel.torch.set_num_threads(1)
    panel.torch.use_deterministic_algorithms(True)
    panel.registration()
    with panel.registered(a.data):
        choices={x['id']:x for x in panel.read(panel.HERE/'cases.json')}
        panel.check(a.case in choices,'not an enrolled design')
        case=choices[a.case]
        src=(a.data/case['file']).read_bytes()
        panel.check(panel.digest(src)==case['sha256'],'changed source')
        top=case['top']
        flags=dict(benchmark=True,contract=panel.CONTRACT,platform=a.platform)
        if a.replay:
            op='replay'
            result,report=dispatch.replay(src,top,a.replay,a.out,**flags)
        else:
            op='optimize'
            result,report=dispatch.optimize(src,top,a.out,arm='respond',attempts=3,
                                            locations=panel.from_paths(a),**flags)
        panel.check(report['source']==panel.digest(src) and report['result']==panel.digest(result)
                    and (report['accepted'] or result==src),'unexpected delivery')
        print(json.dumps(dict(case=a.case,operation=op,routed=a.platform is not None,
                         **{k:report.get(k) for k in ('source','result','accepted','reason','cpu','wall',
                                     'peak_kib','gain_vs_comparator','comparator','first','best')}),
                         indent=2,sort_keys=True))
        if not report['accepted']:return 1
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case')
    for key in ('data','out'):p.add_argument(key,type=Path)
    p.add_argument('--nangate45-2ns',required=True,action='store_true')
    for k in ('platform','replay'):p.add_argument('--'+k,type=Path)
    panel.paths(p)
    sys.exit(run(p.parse_args()))

