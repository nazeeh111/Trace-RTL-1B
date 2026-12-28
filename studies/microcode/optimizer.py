"""Local learned arithmetic synthesis for one explicit combinational contract.

The worker receives sanitized module data only. All acceptance, fallback,
evidence generation and replay live in the independently frozen front end.
Run from a dedicated main process. Every invocation needs a fresh output.
"""
import argparse,base64,json,subprocess,sys
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'steering'))
import circuit_bus
from circuit_bus import (rtl,bounded,PROPOSAL_CPU,cpu,digest,check,CONTRACT)
from circuit_bus import replay
DEFAULT=HERE.parent/'weave/results/val50joint/int8.safetensors'
MODES=('mapping','mapping-future','mixed','trust','future','proxy','static','catalogue','floor','scalars')


def revision():
    manifest=HERE/'sources.txt'
    files=[manifest]+[HERE.parent/k for k in manifest.read_text().splitlines()]
    return digest(b''.join(p.name.encode()+digest(p.read_bytes()).encode() for p in files)
                  +circuit_bus.code().encode())


class Runner:
    def __init__(self,policy):
        mode,weights=policy
        check(mode in MODES,'unknown construction policy')
        self.options=dict(method=mode)
        if mode not in ('static','catalogue','floor','scalars'):
            self.options.update(sha=digest(Path(weights).read_bytes()))
        self.assets=dict(self.options,version=revision())
        self.meta=dict(constructor=self.assets)
        if 'sha' in self.options:self.options['checkpoint']=str(Path(weights).resolve())

    def prepare(self,cfg):
        check(cfg['algorithm']==rtl.code() and self.assets==cfg['frontier']
              and self.assets['version']==revision(),'construction policy changed')
        return {}

    def propose(self,cfg,module,top,history):
        self.prepare(cfg)
        idx=('preferred','compiler','program').index(cfg['cross'])
        check(idx==len(history),'attempt sequence')
        message=dict(module=module,top=top,index=idx,policy=self.options)
        p=subprocess.run([sys.executable,str(HERE/'emit.py')],input=json.dumps(message).encode(),
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1800,check=False)
        check(p.returncode==0,'proposal worker failed')
        record=json.loads(p.stdout)
        info=record['trace']
        info['stats']['worker']=record['engine']
        text=record['rtl']
        return (base64.b64decode(text,validate=True) if text else None),info


Runner.propose=bounded.guard(Runner.propose,cpu,PROPOSAL_CPU)


def optimize(source,top,directory,*,weights=DEFAULT,mode='mapping',contract=None,
             attempts=1,benchmark=False,platform=None):
    with patch.object(rtl,'Runner',Runner):
        return rtl.optimize(source,top,directory,policy=(mode,weights),contract=contract,
                   host='analytic',attempts=attempts,benchmark=benchmark,platform=platform,
                   best_of_eight=True,int8=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',action='store_const',const=CONTRACT,dest='contract')
    p.add_argument('--route',type=Path,dest='platform')
    p.add_argument('--benchmark',action='store_true',help='only for the exact registered source hashes')
    p.add_argument('--weights',type=Path,default=DEFAULT)
    p.add_argument('--mode',choices=MODES,default='mapping')
    p.add_argument('--attempts',type=int,choices=(1,2,3),default=1)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    src=a.source.read_bytes()
    kw=dict(contract=a.contract,platform=a.platform,benchmark=a.benchmark)
    if a.replay:
        out,record=replay(src,a.top,a.replay,a.directory,**kw)
    else:
        out,record=optimize(src,a.top,a.directory,weights=a.weights,mode=a.mode,attempts=a.attempts,**kw)
    print(json.dumps(dict(accepted=record['accepted'],reason=record['reason'],sha256=digest(out),
        report=str(a.directory/'report.json'),output=str(a.directory/'result.v')),indent=2))


if __name__=='__main__':main()
