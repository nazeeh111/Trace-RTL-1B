"""Local verified optimization for the fixed combinational processor contract.

Run one request in a dedicated main-thread process with a fresh destination.
Only the top-level result.v is an output. Subdirectories are evidence and
can contain invalid proposals. Produce the original before loading any
model or solver. Repeat the acceptance decision without the proposer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
SCHEMA='trace-processor-recheck-1'
CONTRACT='nangate45-2ns-binary-combinational'


def sha(data):return hashlib.sha256(data).hexdigest()


def backend():
    if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
    from importlib import import_module
    module=import_module('protocol')
    require(Path(module.__file__).resolve()==HERE/'protocol.py','incorrect deployment backend')
    return module


def require(ok,message):
    if not ok:raise ValueError(message)


def packed(obj):return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'


def cpu():return sum(sum(resource.getrusage(k)[:2]) for k in (0,-1))


def atomic(path,data):
    part=path.with_suffix(path.suffix+'.pending')
    with part.open('xb') as f:f.write(data)
    require(part.read_bytes()==data,'incomplete output')
    part.replace(path)


def locations(root=None):
    """Return committed file locations or the equivalent training directory."""
    protocol=backend()
    parser=argparse.ArgumentParser()
    protocol.options(parser)
    a=parser.parse_args([])
    if root is None:
        a.material=STUDY/'foundry/results'
        a.parts=STUDY/'liveness/results/v3/policy'
        a.extensions=STUDY/'outcomes/results'
        a.critic=STUDY/'forest/results/crit85'
    else:
        a.material=Path(root)
        a.parts=a.material/'liveness/common56/policy'
        a.prior=a.material/'experts/v2/policy'
        a.extensions=a.material/'outcomes'
        a.critic=a.material/'forest/crit85'
    a.nangate45_2ns=True
    return a


class Agent:
    """Adapt the exact registered three submissions to the upstream verifier."""
    def __init__(self,request):
        protocol=backend()
        name,root=request
        bound=protocol.PRIMARY if name is None else name
        require(bound in ('assembled_posterior_routed','assembled_posterior_scale',
              'assembled_completion_learned','sparse4','sparse4_only','sparse4_cuts',
              'assembled_classical_routed','assembled_imitation_routed',
              'assembled_predecessor_routed','sparse4_previous','sparse4_scramble',
              'sparse4_off','sparse4_counter','sparse4_mapping','sparse4_imitate'),
              'unsupported deployment policy')
        self.host,table,conditions=protocol.verify(locations(root),[bound])
        self.plan=table[bound]
        self.assets=dict(name=bound,identity=protocol.digest(protocol.encode(self.plan)),
             protocol=protocol.body(protocol.REGISTER),policies=protocol.body(protocol.PLAN))
        self.meta=dict(assets=self.assets,selected=self.plan)
        self.cross={}
        # The pinned timer must observe match.invoke as its immediate caller.
        # Budget the entire adapter and the inner constructor with one timer.
        self.propose=protocol.panel.bounded.guard(self.submit,protocol.panel.cpu,protocol.PROPOSAL_CPU)

    def prepare(self,cfg):
        from protocol import panel
        require(cfg['frontier']==self.assets and cfg['algorithm']==panel.rtl.code(),'wrong engine')
        j=len(self.cross)
        require(j<3 and cfg==panel.rtl.config(self.assets,j,32,panel.BUDGET['beam'],7,'analytic',True),
                'unregistered local settings')
        self.cross[cfg['cross']]=j
        return self.host.prepare(self.plan[j])

    def submit(self,cfg,module,top,history):
        j=len(history)
        require(self.cross[cfg['cross']]==j and cfg['frontier']==self.assets,'slot mismatch')
        return type(self.host).propose.__wrapped__(self.host,self.plan[j],module,top,history)


def propose(src,top,path,contract,platform,attempts,name,root):
    protocol=backend()
    from practice import describe,patch,aiger_adapter,match,methods
    agent=protocol.panel
    require(contract==agent.CONTRACT and agent.ATTEMPTS==3,'unrecognized contract')
    with patch.object(agent.rtl,'Runner',Agent),patch.object(match,'describe',describe),\
            methods.engines(),aiger_adapter.using():
        return agent.rtl.optimize(src,top,path,contract=contract,platform=platform,benchmark=False,
            attempts=attempts,policy=(name,root),host='analytic',sites=32,beam=agent.BUDGET['beam'],
            limit=7,best_of_eight=True,int8=True)


def check_proposal(src,top,prior,contract,platform):
    path=Path(prior)
    old=json.loads((path/'report.json').read_bytes())
    body=(path/'result.v').read_bytes()
    require(old['accepted'] is True and old['top']==top and old['source']==sha(src)
            and old['result']==sha(body) and body!=src and old['contract']==contract
            and old['benchmark'] is False and old['best_of_eight'] is True
            and old['require_route']==(platform is not None),'invalid prior decision')
    return body,old


def repeat(src,top,prior,path,contract,platform):
    protocol=backend()
    from practice import aiger_adapter
    body,old=check_proposal(src,top,prior,contract,platform)
    with aiger_adapter.using():
        out,proof=protocol.panel.rtl.replay(src,top,prior,path,contract=contract,
                                           benchmark=False,platform=platform)
    require(proof['accepted'] is True and proof['result']==sha(out) and out==body,
            proof.get('reason','independent replay failed'))
    return out,old

def optimize(source,top,directory,*,contract=None,platform=None,mapped_only=False,
             attempts=3,arm=None,material=None,replay=None):
    """Return (RTL bytes, receipt). Rejection always returns the input bytes."""
    src=bytes(source)
    d=Path(directory)
    d.mkdir(parents=True,exist_ok=False)
    out=d/'result.v'
    atomic(out,src)
    summary=d/'report.json'
    stamp=dict(schema=SCHEMA,source=sha(src),result=sha(src),top=top,accepted=False,
               scope='mapped' if mapped_only else 'routed',contract=contract,reason='incomplete')
    atomic(summary,packed(stamp))
    start=cpu()
    wall=time.monotonic()
    answer=src
    try:
        require(contract==CONTRACT,'explicit fixed combinational contract required')
        require(type(mapped_only)==bool and mapped_only==(platform is None),
                'specify a routing platform or the explicit mapped-only scope')
        require(type(attempts)==int and 1<=attempts<=3,'invalid proposal count')
        require(isinstance(top,str) and top,'invalid top')
        protocol=backend()
        protocol.torch.set_num_threads(1)
        protocol.torch.use_deterministic_algorithms(True)
        if replay is None:
            prior=d/'proposal'
            trial,evidence=propose(src,top,prior,contract,platform,attempts,arm,material)
            stamp['initial']='proposal/report.json'
            if not evidence.get('accepted'):
                notes=[]
                for f in sorted((prior/'attempts').glob('attempt-*.json')):
                    r=json.loads(f.read_bytes())
                    notes.append(dict(slot=r['index'],status=r['status'],reason=r.get('reason',''),
                                      proposal_cpu=r['proposal_cpu']))
                stamp['attempts']=notes
                raise ValueError(evidence.get('reason','unverified proposal'))
            require(trial==(prior/'result.v').read_bytes(),'proposal output changed')
        else:
            prev=Path(replay)
            info=json.loads((prev/'report.json').read_bytes())
            require(info['schema']==SCHEMA and info['accepted'] is True and info['source']==sha(src)
                    and info['scope']==stamp['scope'] and info['contract']==contract and info['top']==top
                    and info['initial']=='proposal/report.json','no prior accepted original run')
            prior=prev/'proposal'
            trial=(prev/'result.v').read_bytes()
            require(sha(trial)==info['result'] and sha((prior/'report.json').read_bytes())==info['initial_sha256'],
                    'previous delivery changed')
            stamp['source_report']=sha((prev/'report.json').read_bytes())
        stamp['initial_sha256']=sha((prior/'report.json').read_bytes())
        stamp['independent']='recheck/report.json'
        candidate,old=repeat(src,top,prior,d/'recheck',contract,platform)
        require(candidate==trial and sha((prior/'report.json').read_bytes())==stamp['initial_sha256'],
                'inconsistent result')
        require((d/'recheck/result.v').read_bytes()==candidate,'missing independent result')
        stamp.update(comparator=old['comparator'],first=old['first'],best=old['best'],
                 mapped_gain_vs_comparator=old['gain_vs_comparator'],policy=old['models']['assets'],
                 recheck_sha256=sha((d/'recheck/report.json').read_bytes()))
        answer=candidate
        stamp.update(result=sha(candidate),accepted=True,reason='verified and independently reproduced')
    except Exception as err:
        answer=src
        stamp.update(accepted=False,result=sha(src),reason=(type(err).__name__+' '+str(err))[:360])
    stamp.update(cpu_s=cpu()-start,wall_s=time.monotonic()-wall,
                 peak_process_kib=max(resource.getrusage(i).ru_maxrss for i in (0,-1)))
    if stamp['accepted']:
        require(out.read_bytes()==src,'delivery directory changed')
        atomic(out,answer)
    atomic(summary,packed(stamp))
    return out.read_bytes(),stamp


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',dest='contract',action='store_const',const=CONTRACT)
    scope=p.add_mutually_exclusive_group()
    scope.add_argument('--route',dest='platform',type=Path)
    scope.add_argument('--mapped-only',action='store_true')
    p.add_argument('--replay',type=Path)
    p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--arm')
    p.add_argument('--material',type=Path,help='optional original training directory')
    args=vars(p.parse_args())
    args['source']=args['source'].read_bytes()
    _,receipt=optimize(**args)
    print(json.dumps({k:receipt[k] for k in ('accepted','scope','result','reason','cpu_s')},sort_keys=True))

