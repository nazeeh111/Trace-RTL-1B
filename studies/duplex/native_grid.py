"""Sample all eight interacting edits for physical supervision.

The design draw is uniform within fitting and diagnostic strata.
No winner, CPU candidate, or internal test row is selected by area.
This alternate native-repair flow does not replace any registered run.
"""
from silhouette import Path,sha,require,argparse,measure,code as guarded
from unittest.mock import patch
import routes
import silhouette
import random


def schedule():
    g=random.Random(319217)
    used=(5,27,28,37)
    fit=g.sample([j for j in range(160) if j%8<6 and j not in used],24)
    seen=g.sample(list(range(7,160,8)),8)
    rows=[]
    for i,k in enumerate(seen):rows.extend(fit[i*3:i*3+3]+[k])
    return rows


def version():
    return sha(Path(__file__).read_bytes()+guarded().encode())


def run(a):
    original=routes.route
    def native(folder,destination,platform,*,side,repair,targeted):
        require(repair is True and targeted=='guarded','physical contract')
        v=original(folder,destination,platform,side=side,repair=True,targeted=False)
        if v.get('verified'):
            require(v.get('side')==side and v.get('repair') and v.get('targeted') is False and
                    v.get('density')==.4,'native mismatch')
        return v
    a.draw=0
    require(0<=a.shard<a.workers and 1<=a.rounds<=8,'batch')
    ordered=schedule()
    a.rows=ordered[a.shard:4*a.rounds:a.workers]
    require(a.rows,'empty')
    print('order',ordered,'shard',a.rows,'engine',version(),flush=True)
    with patch.object(routes,'route',native),patch.object(silhouette,'code',version):
        measure(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','data','out','platform'):p.add_argument(k,type=Path)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--repeats',type=int,default=1,choices=[1,2])
    run(p.parse_args())
