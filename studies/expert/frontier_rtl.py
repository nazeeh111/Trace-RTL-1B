"""Whole-module proposals from a live-column circuit policy.

Use the frozen proof engine unchanged. The new decoder supplies alternate
derivations inside the signed choice graph. Never mark this procedure as
the original frozen model. Run from a dedicated main-thread process.
"""
import sys
import json
import time
import argparse
import threading
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
from guidance import code as guide_code,build,check,sha,visits,torch,Counter
from policybeam import search
from rollout import prices
from phase import code as prices_code
HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
PANEL=STUDIES.parent/'forge'/'evaluation'
# Isolate identically named Python modules in the original word compiler.
sys.path[:]=[s for s in sys.path if Path(s).resolve()!=HERE]
sys.path.insert(0,str(PANEL))
sys.path.append(str(STUDIES))
import bounded
import local
import models
import crosscut
from lock import PROPOSAL_CPU,ATTEMPTS,digest,encode,verify,environment
from proof import (inspect_source,CONTRACT,MAPS,LIB_SHA,reason,same_impl,certify,cpu,write)
from match import invoke,rank,verify_ref,peak


def code():
    return sha(Path(__file__).read_bytes()+(STUDIES/'bounded.py').read_bytes()+
               (guide_code()+prices_code()).encode())


def config(assets,which,sites=80,beam=4,limit=10,host='learned',q8=False):
    check(1<=sites<=384 and 1<=beam<=16 and 2<=limit<=10,'search budget')
    check(host in ('learned','analytic') and which in range(3),'plan')
    # Use the upstream assembly path with external multi-output proposals.
    fixed=host=='analytic'
    return dict(method='assemble',beam=8,windows=False,unique=True,contraction=1,
        guard='fold' if fixed else 'paired-f17',price='typed' if fixed else 'phase9',
        word='analytic' if fixed else 'word3000',cross=('preferred','compiler','program')[which],
        cross_sites=sites,cross_beam=beam,cross_limit=limit,borrow=(3,0,4)[which],
        relax=which!=1,int8=q8,frontier=assets,algorithm=code())


class Runner:
    def __init__(self,policy):
        self.host=models.Models()
        self.meta=self.host.meta
        self.policy,self.assets=build(policy)
        self.meta['frontier']=self.assets

    def prepare(self,cfg):
        check(cfg['frontier']==self.assets and cfg['algorithm']==code(),'policy changed')
        nets=self.host.prepare(cfg)
        check('pair' not in nets and not cfg['windows'],'unexpected gate policy')
        nets['pair']=self.policy
        return nets

    def decode(self,requests,model,*,beam,limit,extra):
        check(model[2] is self.policy and extra==0 and len(requests)<=384,'unexpected dispatcher')
        if not requests:return [],[]
        proposals,expanded,stats=search(requests,self.policy,beam,extra)
        # The assembler accepts up to three choices per equivalence class.
        # Do not silently replace them by a single winning trajectory.
        scores=prices([(p,z) for (p,_),z in zip(requests,proposals,strict=True)])
        groups=[]
        for (p,cap),seq,charges in zip(requests,proposals,scores,strict=True):
            check(len(charges)==len(seq) and cap<=limit,'excess proposals')
            seq=[sol for _,_,sol in sorted((q,i,sol) for i,(sol,q) in enumerate(zip(seq,charges)))]
            for sol in seq:sol.verify(p)
            groups.append(seq)
        self.stats.update(stats)
        return groups,expanded

    def propose(self,cfg,module,top,history):
        nets=self.prepare(cfg)
        self.stats=Counter()
        before=visits(self.policy)
        calls=self.policy.stats.copy()
        with patch.object(crosscut,'solve',self.decode):
            result,trace=self.host.run(cfg,module,top,history,nets)
        route=visits(self.policy)-before
        trace['guidance_stats']=dict(frontier=dict(self.stats),evaluations=dict(self.policy.stats-calls))
        trace['routing_stats']=dict(states=sum(route.values()),distinct=len(route))
        return result,trace


Runner.propose=bounded.guard(Runner.propose,cpu,PROPOSAL_CPU)


def generate(src,top,d,receipt,policy,sites,beam,limit,host,attempts,benchmark,platform,strict,q8):
    check(receipt['contract']==CONTRACT,'explicit fixed timing and I/O contract required')
    check(type(attempts) is int and 1<=attempts<=ATTEMPTS,'attempts')
    check(threading.current_thread()==threading.main_thread(),'use the main thread')
    check(digest(src)==receipt['source'],'source changed')
    data,canonical=inspect_source(src,top,d/'front',benchmark)
    parent=verify()
    runtime=environment()
    receipt.update(frozen=parent['identity'],frozen_scope='upstream verifier and compiler',
                   algorithm=code(),tools=runtime,library=LIB_SHA)
    t=cpu()
    runner=Runner(policy)
    plan=[config(runner.assets,i,sites,beam,limit,host,q8) for i in range(attempts)]
    for cfg in plan:runner.prepare(cfg)
    receipt.update(plan=plan,models=runner.meta,load_cpu=cpu()-t)
    stamp=digest(encode([parent['identity'],runtime,digest(src),top,CONTRACT,canonical,plan]))
    case=dict(top=top,id='local')
    refs=verify_ref(d/'references',stamp,src,case,canonical,MAPS if strict else ['abc'])
    base=refs['abc']
    receipt['references']={k:dict(valid=v['valid'],area=v.get('area'),slack=v.get('slack'),
                reason=v.get('reason'),request=v['request']) for k,v in refs.items()}
    check(base['valid'] and all(r['verified'] for r in refs.values()),'incomplete or infeasible reference')
    winner=min((k for k,r in refs.items() if r['valid']),key=lambda k:refs[k]['area'])
    receipt['comparator']=winner
    directory=d/'attempts'
    rows=invoke(directory,stamp,src,case,data,canonical,runner,'frontier',plan,base,True)
    choice=rank(rows,src,base)
    receipt.update(first=rank(rows[:1],src,base),best=choice,proposal_cpu=sum(r['proposal_cpu'] for r in rows),
                   verification_cpu=sum(r.get('verification',{}).get('cpu',0.) for r in rows))
    check(choice['accepted'] and choice['area']<refs[winner]['area'],'no verified improvement over reference')
    candidate=(directory/('candidate-%d.v'%choice['selected'])).read_bytes()
    check(digest(candidate)==choice['result'],'candidate changed')
    evidence=certify(d,src,candidate,top,canonical=canonical,route=platform,
                     targeted='guarded' if platform is not None else False)
    receipt['evidence']=evidence
    check(evidence['accepted'],evidence['reason'])
    independent=evidence['independent']
    expected=rows[choice['selected']-1]['verification']['evidence']['check']['result_impl']
    check(same_impl(independent['original_impl'],base['second']['impl']) and
          same_impl(independent['result_impl'],expected),'inconsistent implementation on recheck')
    if strict and platform is not None:
        from physical_comparison import compare
        verified=compare(d/'strongest',src,top,canonical,refs,platform,evidence)
        receipt['routed_comparator']=verified
        check(verified['verified'],'stronger routed comparator or incomplete check')
    receipt['gain_vs_comparator']=1.-choice['area']/refs[winner]['area']
    return candidate


def optimize(source,top,directory,*,contract=None,policy=None,attempts=ATTEMPTS,sites=80,beam=4,limit=10,
             host='learned',benchmark=False,platform=None,best_of_eight=True,int8=False):
    src=bytes(source)
    d=Path(directory)
    d.mkdir(parents=True,exist_ok=False)
    out=d/'result.v'
    out.write_bytes(src)
    path=d/'report.json'
    receipt=dict(source=digest(src),top=top,program='frontier',contract=contract,
          benchmark=benchmark,require_route=platform is not None,best_of_eight=best_of_eight,
          requested_attempts=attempts,accepted=False,result=digest(src),reason='incomplete')
    write(path,receipt)
    tic=cpu();start=time.monotonic()
    try:
        if policy is None:
            policy='cofactor@'+str(HERE/'results/cofactor/cells-663/best.safetensors')
        torch.set_num_threads(1)
        candidate=generate(src,top,d,receipt,policy,sites,beam,limit,host,attempts,benchmark,
                           platform,best_of_eight,int8)
        tmp=d/'candidate.partial'
        tmp.write_bytes(candidate)
        check(tmp.read_bytes()==candidate,'candidate write failure')
        receipt.update(result=digest(candidate),accepted=True,reason='verified improvement')
    except Exception as e:
        receipt.update(result=digest(src),accepted=False,reason=reason(e))
    receipt.update(cpu=cpu()-tic,wall=time.monotonic()-start,peak_kib=peak())
    write(path,receipt)
    if receipt['accepted']:tmp.replace(out)
    return out.read_bytes(),receipt


replay=local.replay


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',action='store_true')
    p.add_argument('--route',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--policy')
    p.add_argument('--host',choices=('learned','analytic'),default='learned')
    p.add_argument('--int8',action='store_true',help='quantize host networks, use a quantized policy separately')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--default-reference',action='store_true',help='compare to the standard ABC path only')
    for k,v in dict(attempts=ATTEMPTS,sites=80,beam=4,limit=10).items():p.add_argument('--'+k,type=int,default=v)
    args=p.parse_args()
    kw=dict(contract=CONTRACT if args.nangate45_2ns else None,benchmark=args.benchmark,platform=args.route)
    source=args.source.read_bytes()
    if args.replay:
        result,report=replay(source,args.top,args.replay,args.directory,**kw)
    else:
        result,report=optimize(source,args.top,args.directory,policy=args.policy,host=args.host,
            int8=args.int8,sites=args.sites,beam=args.beam,limit=args.limit,attempts=args.attempts,
            best_of_eight=not args.default_reference,**kw)
    print(json.dumps(dict(accepted=report['accepted'],reason=report['reason'],result=digest(result)),sort_keys=True))
