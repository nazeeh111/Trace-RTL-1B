"""Whole-design optimizer with observational alternatives.

All gates use the existing verifier. This module supplies additional
internal functions and nothing else. Use a dedicated main process.
"""
import observation
import tournament
import frontier_rtl as rtl
from frontier_rtl import (patch,config,Runner as Parent,Path,CONTRACT,check,digest,
                         crosscut,bounded,cpu,PROPOSAL_CPU,ATTEMPTS,code as parent_code)
import json
import argparse


def revision():
    return digest(Path(__file__).read_bytes()+(observation.code()+parent_code()).encode())


class Runner(Parent):
    def __init__(self,policy):
        self.extra=False
        if not policy.startswith('observed:'):
            super().__init__(policy)
            return
        _,level,rank,which=policy.split(':',3)
        super().__init__(which)
        self.depth=int(level)
        check(1<=self.depth<=6,'observation depth')
        self.critic,meta=observation.cost_model(rank)
        self.assets=dict(method='observed',code=revision(),depth=self.depth,model=self.assets,**meta)
        self.meta['frontier']=self.assets
        self.extra=True

    def expand(self,*args,**kwargs):
        return observation.expand(crosscut,*args,depth=self.depth,critic=self.critic,**kwargs)

    def propose(self,*args):
        if self.extra:
            check(self.assets['code']==revision(),'changed proposal code')
            with patch.object(crosscut,'expand',self.expand):
                return Parent.propose.__wrapped__(self,*args)
        return Parent.propose.__wrapped__(self,*args)


Runner.propose=bounded.guard(Runner.propose,cpu,PROPOSAL_CPU)


def optimize(source,top,directory,*,depth=3,critic='nominal',policy=None,**kwargs):
    if policy is None:policy='cofactor@'+str(rtl.HERE/'results/cofactor/cells-663/best.safetensors')
    with patch.object(rtl,'Runner',Runner):
        return rtl.optimize(source,top,directory,policy=f'observed:{depth}:{critic}:{policy}',**kwargs)


def compare(args):
    with patch.object(tournament,'Runner',Runner):tournament.run(args)


replay=rtl.replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('output',type=Path)
    p.add_argument('--nangate45-2ns',action='store_true')
    p.add_argument('--route',type=Path)
    p.add_argument('--policy')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--default-reference',action='store_true')
    p.add_argument('--host',choices=('learned','analytic'),default='learned')
    p.add_argument('--int8',action='store_true')
    p.add_argument('--critic',default='nominal')
    p.add_argument('--replay',type=Path)
    for name,v in dict(depth=3,sites=80,beam=4,limit=10,attempts=ATTEMPTS).items():
        p.add_argument('--'+name,type=int,default=v)
    a=p.parse_args()
    kw=dict(contract=CONTRACT if a.nangate45_2ns else None,platform=a.route,benchmark=a.benchmark)
    src=a.source.read_bytes()
    if a.replay:
        result,report=replay(src,a.top,a.replay,a.output,**kw)
    else:
        result,report=optimize(src,a.top,a.output,policy=a.policy,critic=a.critic,depth=a.depth,
            sites=a.sites,beam=a.beam,limit=a.limit,attempts=a.attempts,host=a.host,
            best_of_eight=not a.default_reference,int8=a.int8,**kw)
    print(json.dumps(dict(result=digest(result),accepted=report['accepted'],reason=report['reason'])))


if __name__=='__main__':main()
