"""Train the route calibration with a fixed source tree per process.

Only cache the transitive source digest for one training call. Recompute
it from the original sources before exiting, independently of the stored
checkpoint. This leaves the training definition and export bytes intact.
"""
from refinement import Path,require,argparse,run,cpu,code
from unittest.mock import patch
import refinement


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lanes','words','routes','out'):p.add_argument(k,type=Path)
    for k,v in dict(rounds=4,end=256,width=32,batch=12,epochs=20).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--seed',type=int,nargs='+',default=[6511,8431,9067])
    p.add_argument('--objective',nargs='+',choices=['contrast','point'],default=['contrast','point'])
    a=p.parse_args()
    start=cpu()
    name=code()
    print('training definition',name,'cpu',cpu()-start,flush=True)
    with patch.object(refinement,'code',lambda:name):run(a)
    require(code()==name,'training code changed')
