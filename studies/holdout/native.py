"""Explicit alternative OpenROAD sizing mode for local V3 optimization.

The registered panel always retains its original guarded sizing. This
entry point uses native repair_design for both sides including the
alternate reference, with no hand-selected drive-strength replacements.
Run in a dedicated process with a new output directory.
"""
from contextlib import contextmanager,nullcontext
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import sys
import threading
import panel
import dispatch
import physical
import physical_comparison


@contextmanager
def sizing():
    if threading.current_thread()!=threading.main_thread():
        raise ValueError('use a dedicated main process')
    original=physical.route
    if original is not physical_comparison.route:raise ValueError('different sizing engines')
    def native(src,d,platform,name='candidate',*,side=None,density=.40,repair=False,targeted=False):
        if targeted!='guarded' or not repair or density!=.40:raise ValueError('unexpected physical request')
        result=original(src,d,platform,name,side=side,density=density,repair=True,targeted=False)
        if result['targeted'] is not False or result['repair'] is not True:
            raise ValueError('wrong sizing policy')
        print('native',name,result.get('verified'),result.get('area'),result.get('slack'),
              result.get('error',''),flush=True)
        return result
    with patch.object(physical,'route',native),patch.object(physical_comparison,'route',native):yield


def optimize(source,top,out,*,platform,contract=None,benchmark=False,locations=None):
    if platform is None:raise ValueError('routing platform required')
    with sizing():
        return dispatch.optimize(source,top,out,platform=platform,contract=contract,
                                 locations=locations,benchmark=benchmark,arm='respond',attempts=3)


def replay(source,top,previous,out,*,platform,contract=None,benchmark=False):
    if platform is None:raise ValueError('routing platform required')
    with sizing():
        return dispatch.replay(source,top,previous,out,platform=platform,
                               contract=contract,benchmark=benchmark)


def execute(a):
    if a.enrolled:
        panel.registration()
        rows=panel.read(panel.HERE/'cases.json')
        case=next(x for x in rows if x['id']==a.top)
        src=(a.source/case['file']).read_bytes()
        top=case['top']
        if dispatch.digest(src)!=case['sha256']:raise ValueError('different benchmark')
        scope=panel.registered(a.source)
    else:
        src=a.source.read_bytes()
        top=a.top
        scope=nullcontext()
    dispatch.rtl.torch.set_num_threads(1)
    dispatch.rtl.torch.use_deterministic_algorithms(True)
    flags=dict(contract=dispatch.CONTRACT,platform=a.platform,benchmark=a.enrolled)
    with scope:
        if a.replay:generated,report=replay(src,top,a.replay,a.out,**flags)
        else:generated,report=optimize(src,top,a.out,locations=dispatch.from_paths(a),**flags)
    if not report['accepted'] and generated!=src:raise ValueError('fallback mismatch')
    print(json.dumps(dict(result=dispatch.digest(generated),accepted=report['accepted'],
                         reason=report['reason'],sizing='native',cpu=report.get('cpu')),indent=2))
    return 0 if report['accepted'] else 1


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('source',type=Path)
    arg.add_argument('top')
    arg.add_argument('out',type=Path)
    arg.add_argument('--platform',type=Path,required=True)
    arg.add_argument('--nangate45-2ns',action='store_true',required=True)
    arg.add_argument('--replay',type=Path)
    arg.add_argument('--enrolled',action='store_true',
                    help='source is reconstructed enrollment folder and top is case ID')
    dispatch.paths(arg)
    sys.exit(execute(arg.parse_args()))

