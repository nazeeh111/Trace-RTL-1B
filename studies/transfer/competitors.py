"""Pure AIG rewrite baselines for the independent transfer study.

The pinned recent Berkeley build has an explicit support limit for the
truth-table rewriter. For larger designs register local optimization in
partitions, with a deterministic seed and one thread. Use the same CEC
and full-module candidate admission as for the learned generators.
"""
import wirebench as wire
from unittest.mock import patch
from pathlib import Path
import argparse


CLASSICAL=('abc2','cuts','deep')
NARROW=('wire','tight','cell')
WINDOW=wire.RECIPES['window']
PARTS={
    'wire':WINDOW,
    'tight':('read_lib -w cells.lib;strash;amap;stochmap -N 12 -P 1 -S 17 -I 6 -o '
             '"strash; &get; &syn2; &rewire2 -I 500 -J 16 -S 17 -R 1; &put; amap";strash'),
    'cell':('read_lib -w cells.lib;strash;amap;stochmap -N 14 -P 1 -S 83 -I 4 '
             '"strash; &get; &rewire2 -I 100 -J 8 -M 1 -A 1 -S 83; &put; amap";strash'),
}


def config():
    return dict(source=wire.REVISION,tar_sha256=wire.ARCHIVE,limit=wire.BUDGET,threshold=14,
                direct={q:wire.RECIPES[q] for q in CLASSICAL+NARROW},large=PARTS)


def emit(module,top,method,binary):
    g,x=wire.lower(module)
    wide=g.n>14 and method in PARTS
    with patch.dict(wire.RECIPES,PARTS if wide else {}):
        proposal,q=wire.execute(g,method,binary)
    program=wire.sha((str(wide)+'/'+method+'/'+q['result']).encode())
    return proposal.verilog(top,module['ports'],recover=False).encode(),dict(method=method,
        candidate=q['result'],graph=q['after'],program=program,seed_graphs=[q['first']],
        stats=dict(abc_cpu=q['cpu'],inputs=g.n,internal_x=x,windowed=bool(wide)))


def exercise(binary,scripts,inputs):
    for n in inputs:
        for q in scripts:
            large=wire.example(n).n>14 and q in PARTS
            with patch.dict(wire.RECIPES,PARTS if large else {}):wire.test(binary,[q],[n])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary',type=Path)
    p.add_argument('--inputs',nargs='+',type=int,default=[4,16,32])
    p.add_argument('--commands',nargs='+',choices=CLASSICAL+NARROW,default=list(NARROW))
    a=p.parse_args()
    exercise(a.binary,a.commands,a.inputs)
