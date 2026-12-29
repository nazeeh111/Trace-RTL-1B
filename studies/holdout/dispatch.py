"""Local and evaluation runner for the same proof-gated V3 programs.

The host supplies a sanitized combinational graph only. Subprocesses
receive no original file or destination. Adaptive proposals see just their
own prior submission IDs and the corresponding public measurement fields.
Whole-design verification and the final copy decision are in the parent.
Run in a dedicated process with a new destination.
"""
from plans import (Path,STUDY,HERE,ARMS,WORDS,RESPONSE,SPARSE,BUDGET,check,locate,confirm,raw,digest,version)
import sys,base64,json,subprocess,argparse
from contextlib import contextmanager
from unittest.mock import patch
sys.path.insert(0,str(STUDY/'independent'))
import methods
from methods import bounded,tournament,models,PROPOSAL_CPU,cpu,ATTEMPTS,composition
from circuit_bus import rtl,CONTRACT,replay as base_replay
from policybeam import Solution
import aiger_adapter

ROOT=HERE.parent.parent


def worker(name,data):
    proc=subprocess.run([sys.executable,str(HERE/(name+'_worker.py'))],input=json.dumps(data,
            allow_nan=False).encode(),capture_output=True,check=False,timeout=3600)
    check(proc.returncode==0,'proposal process failed ('+name+', '+str(proc.returncode)+')')
    return json.loads(proc.stdout)


class Runner:
    def __init__(self,policy):
        self.arm,where=policy
        self.locations={k:str(Path(v).resolve()) for k,v in where.items()
                        if k in ('prior','parts') and v}
        self.assets,self.files=locate(self.arm,where)
        self.bundle=None
        self.host=models.Models()
        self.meta=dict(construction=self.assets,local=self.host.meta)
        self.input=dict(config=self.assets,assets=self.files,locations=self.locations)

    def prepare(self,cfg):
        check(raw(cfg['frontier'])==raw(self.assets) and cfg['algorithm']==rtl.code(),
              'changed proposal plan')
        confirm(self.input)
        nets=self.host.prepare(cfg)
        check('pair' not in nets and not cfg['windows'] and cfg['guard']=='fold','unexpected host')
        nets['pair']=self
        return nets

    def decode(self,requests,model,*,beam,limit,extra):
        check(model[2] is self and extra==0 and len(requests)<=384,'invalid batch')
        if not requests:return [],[]
        args=[[p.inputs,p.allowed,p.mask,k] for p,k in requests]
        result=worker('gate',dict(self.input,rows=args,beam=beam,limit=limit))
        # Interpret each answer independently on the original request.
        # A failed verifier rejects the whole proposed edit.
        plans=[]
        for (p,cap),group in zip(requests,result['result'],strict=True):
            seq=[]
            for gates,roots in group:
                sol=Solution(tuple(map(tuple,gates)),tuple(roots))
                check(len(gates)<=cap and sol.verify(p),'unproved block')
                seq.append(sol)
            plans.append(seq)
        fees=rtl.prices([(p,z) for (p,_),z in zip(requests,plans,strict=True)])
        for i,(options,prices) in enumerate(zip(plans,fees,strict=True)):
            check(len(options)==len(prices),'unmatched circuit prices')
            plans[i]=[options[j] for j in sorted(range(len(options)),key=lambda j:(prices[j],j))]
        self.events.append(result['stats'])
        counts=result['expanded']
        check(len(counts)==len(requests) and all(type(t) is int and t>=0 for t in counts),'work count')
        return plans,counts

    def propose(self,cfg,module,top,history):
        nets=self.prepare(cfg)
        idx=('preferred','compiler','program').index(cfg['cross'])
        check(idx==len(history),'order of requests')
        if ARMS[self.arm][2]!='local':
            if self.arm in WORDS:
                key=digest(raw([self.assets,module,top]))
                if idx==0:self.bundle=None
                if self.bundle is not None and self.bundle[0]==key:
                    result=self.bundle[1][idx]
                else:
                    params=dict(self.input,module=module,top=top,index=0)
                    if self.arm in RESPONSE:
                        params.update(index=idx,history=[
                            {k:m[k] for k in ('program','area','slack') if k in m}
                            for m in history])
                    response=worker('word',params)['result']
                    if len(response)==1 and self.arm in RESPONSE:
                        result=response[0]
                    else:
                        check(len(response)==3,'missing submissions')
                        self.bundle=(key,response)
                        result=response[idx]
                if idx==2:self.bundle=None
            else:result=worker('word',dict(self.input,module=module,top=top,index=idx))
            trace=result['trace']
            if not trace.get('local'):
                v=result['rtl']
                return (base64.b64decode(v,validate=True) if v else None),trace
            check(result['rtl'] is None,'ambiguous proposal')
        self.events=[]
        with patch.object(rtl.crosscut,'solve',self.decode):
            text,trace=self.host.run(cfg,module,top,history,nets)
        trace['guidance_stats']=dict(calls=self.events,arm=self.arm,path='local')
        return text,trace


Runner.propose=bounded.guard(Runner.propose,cpu,PROPOSAL_CPU)


def optimize(source,top,directory,*,arm='respond',locations=None,contract=None,
             attempts=3,benchmark=False,platform=None):
    """Return input bytes unless the externally repeated checks authorize use."""
    if locations is None:
        parser=argparse.ArgumentParser()
        paths(parser)
        locations=from_paths(parser.parse_args([]))
    with patch.object(rtl,'Runner',Runner),aiger_adapter.using():
        return rtl.optimize(source,top,directory,policy=(arm,locations or {}),
            contract=contract,attempts=attempts,benchmark=benchmark,platform=platform,
            host='analytic',sites=32,beam=BUDGET['beam'],limit=7,best_of_eight=True,int8=True)


def replay(source,top,previous,directory,*,contract=None,benchmark=False,platform=None):
    with aiger_adapter.using():
        return base_replay(source,top,previous,directory,contract=contract,benchmark=benchmark,
                           platform=platform)


def from_paths(a):
    root=a.weights
    emission=a.circuits
    return dict(process=emission/'process.safetensors',big=emission/'readout.safetensors',timing=emission/'timing.safetensors',
                hazard=emission/'hazard.safetensors',motion=emission/'motion.safetensors',
                joint=root/'joint.safetensors',structure=root/'structure.safetensors',
                shuffled=root/'shuffled.safetensors',random=root/'random.safetensors',
                live=a.live,parts=a.parts,prior=a.prior)


def paths(p):
    p.add_argument('--weights',type=Path,default=STUDY/'closure/results/nominators')
    p.add_argument('--circuits',type=Path,default=STUDY/'whole/results/weights')
    p.add_argument('--live',type=Path,default=STUDY/'liveness/results/v3')
    p.add_argument('--prior',type=Path,default=STUDY/'expert/results/sparse2/policy')
    p.add_argument('--parts',type=Path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',dest='contract',action='store_const',const=CONTRACT)
    p.add_argument('--arm',default='respond',choices=sorted(ARMS))
    p.add_argument('--replay',type=Path)
    p.add_argument('--route',dest='platform',type=Path)
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--attempts',type=int,choices=tuple(range(1,ATTEMPTS+1)),default=3)
    paths(p)
    a=p.parse_args()
    src=a.source.read_bytes()
    kw=dict(contract=a.contract,platform=a.platform,benchmark=a.benchmark)
    if a.replay:out,r=replay(src,a.top,a.replay,a.directory,**kw)
    else:out,r=optimize(src,a.top,a.directory,locations=from_paths(a),arm=a.arm,attempts=a.attempts,**kw)
    print(json.dumps(dict(accepted=r['accepted'],reason=r['reason'],result=digest(out),
              report=str(a.directory/'report.json'),output=str(a.directory/'result.v')),indent=2))


if __name__=='__main__':main()

