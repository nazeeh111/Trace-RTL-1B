"""Compare frontier programs through the unchanged evaluation interface.

Write or validate the plan before reading any benchmark. Policy paths
are local and never serialized. All additional trials remain separate
from the sealed primary panel. One process owns each design/arm pair.
"""
from frontier_rtl import (Runner,config,check,digest,code,Path,json,models,bounded,
                     verify,encode,cpu,ATTEMPTS,PROPOSAL_CPU,torch,patch)
import match
import resynthesis
import re
import argparse
import time


def revision():
    return digest(Path(__file__).read_bytes()+code().encode())


class Programs:
    def __init__(self,a):
        lock=verify()
        self.plans={}
        self.children={}
        self.meta={}
        self.parent=models.Models(a.compact,None)
        self.meta['parent']=self.parent.meta
        check(0<a.slots<=ATTEMPTS,'proposal budget')
        for item in a.methods:
            label,spec=item.split('=',1)
            check(re.fullmatch('[A-Za-z][A-Za-z0-9_-]*',label) and
                label not in ('references','parent') and label not in self.plans,'invalid name')
            if spec.startswith('frozen:'):
                stem=spec.split(':')[1]
                plans=lock['recipe']['plans'][stem]
                check(len(plans)>=a.slots and spec=='frozen:'+stem,'invalid original plan')
                choices=plans[:a.slots]
            else:
                host,bits,policy=spec.split(':',2)
                check(bits in ('full','int8'),'host precision')
                child=Runner(policy if policy!='none' else 'ordered')
                self.children[label]=child
                self.meta[label]=child.meta
                choices=[]
                for i in range(a.slots):
                    cfg=config(child.assets,i,a.sites,a.beam,a.limit,host,bits=='int8')
                    if policy=='none':cfg['cross']=None
                    choices.append(cfg)
            self.plans[label]=[dict(c,trial=label,revision=revision(),upstream=lock['identity'])
                               for c in choices]

    def prepare(self,cfg):
        return self.children.get(cfg['trial'],self.parent).prepare(cfg)

    def propose(self,cfg,module,top,history):
        check(cfg in self.plans[cfg['trial']],'unregistered method')
        child=self.children.get(cfg['trial'])
        if child is None:return self.parent.propose(cfg,module,top,history)
        # The same outer cumulative timer covers both proposal algorithms.
        return Runner.propose.__wrapped__(child,cfg,module,top,history)


Programs.propose=bounded.guard(Programs.propose,cpu,PROPOSAL_CPU)


def run(a):
    t=cpu()
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    programs=Programs(a)
    plans=programs.plans
    content=json.dumps(plans,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
    if a.register:
        with a.plan.open('xb') as f:f.write(content)
    check(a.plan.read_bytes()==content,'plan or weights changed')
    print('plan',digest(content),digest(encode(plans)),'load CPU',round(cpu()-t,3),flush=True)
    if a.plan_only:return
    check(a.nangate45_2ns,'missing timing contract')
    a.development=a.plan
    a.backbone=a.extra=None
    a.existing=False
    a.store_rtl=True
    # Preserve the inspection, timing contract, SHA checks, trial order,
    # feedback channel, verification memo and independent replay of match.
    with patch.object(models,'Models',lambda *args:programs),patch.object(
            resynthesis,'propose',bounded.guard(resynthesis.propose,cpu,PROPOSAL_CPU)):
        match.evaluate(a)
    print('process',cpu()-t,time.monotonic()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','cases','out','plan'):p.add_argument(name,type=Path)
    p.add_argument('methods',nargs='+')
    for name in ('only','arms'):p.add_argument('--'+name,nargs='+')
    for name in ('plan-only','register','references-only','nangate45-2ns'):
        p.add_argument('--'+name,action='store_true')
    for k,v in dict(sites=80,beam=4,limit=10,slots=ATTEMPTS).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--compact',type=Path)
    run(p.parse_args())
