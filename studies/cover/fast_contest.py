"""Controlled latency study, including each model call in the CPU budget.

Use the same flow, perturbations, descent and optional crossover procedures
as contest.py. One fixture may compare both backends and analytic search.
"""
import contest
from contest import HERE,check,digest,Path,torch,argparse
from unittest.mock import patch
from sprint import Runtime,infer,read


def load(data):
    key,path=str(data).split('@',1)
    path=Path(path)
    check(key in ('tensor','native'),'backend')
    model=read(path)
    if key=='native':model=Runtime(model)
    return model,key


def fingerprint():
    return {k:digest(HERE/k) for k in ('rapid.py','rapid.cpp','sprint.py','fast_contest.py',
                                        'learn.py','paths.py','paths.cpp','fit.py','search.py')}


def run(a):
    check(a.factor>0 and 1<=a.steps<=256 and a.trial>=0,'budget')
    if not a.out.exists():a.out.mkdir(parents=True)
    # The reference runner binds all runtime configuration to JSON.
    # Include the extra source hashes and backend name in the metadata.
    def backend(path):
        net,k=load(path)
        return net,dict(implementation=k,code=fingerprint(),torch=str(torch.__version__))
    def path_digest(path):
        name=str(path)
        return digest(Path(name.split('@',1)[1]) if name.startswith(('native@','tensor@')) else path)
    with patch.object(contest,'infer',infer),patch.object(contest,'load',backend),patch.object(contest,'digest',path_digest):
        contest.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','out'):p.add_argument(key,type=Path)
    p.add_argument('--model',action='append',required=True,metavar='KEY=BACKEND@FILE')
    p.add_argument('--fold',choices=('dev','validation','transfer'),default='dev')
    p.add_argument('--programs',nargs='+',choices=['plain','cross'],default=['plain','cross'])
    p.add_argument('--regimes',nargs='+',choices=['fixed','capped'],default=['fixed','capped'])
    for k,v in dict(seed=941,steps=16,factor=1.,trial=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
