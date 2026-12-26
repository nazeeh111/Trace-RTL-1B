"""Whole-RTL vector proposals and independent replay under one fixed contract.

Always use a fresh destination. Source, generated RTL and implementation
directories remain local. Run the API in a dedicated main-thread process.
"""
from pathlib import Path
import sys
import argparse
import json
import threading
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
# Load the frozen backend before exposing local research modules with
# potentially overlapping names. These command-line entry points run in
# dedicated processes, so the two quotient implementations cannot mix.
sys.path[:]=[x for x in sys.path if Path(x).resolve()!=HERE]
sys.path.insert(0,str(HERE.parent/'expert'))
import visible
sys.path.insert(0,str(HERE))
from visible import (rtl,tournament,check,CONTRACT,ATTEMPTS,digest,bounded,cpu,PROPOSAL_CPU)
from slices import choose,splice,fingerprint
from routing import uniform
from oracle import DP,trace,revision,greedy
from chooser import restore,decode,file_sha,fingerprint as policy_stamp


def code():
    return digest(Path(__file__).read_bytes()+(fingerprint()+revision()+policy_stamp()+rtl.code()).encode())


def load(policy):
    name,_,path=policy.partition('@')
    choices=['choice','plain','axial','lifted','greedy','fixed2','fixed4','fixed8']
    check(name in choices,'unknown steering strategy')
    if name in ('choice','plain'):
        net,info=restore(Path(path))
        return net,dict(method=name,model=file_sha(Path(path)),precision=info['precision'],code=code())
    check(not path,'unexpected weights')
    return None,dict(method=name,code=code())


def derive(name,net,table,index):
    k=table.selectors
    if name in ('choice','plain'):
        _,plan,steps=decode(net,table,name=='choice',index)
    elif name=='axial':
        dp=DP(table.data)
        _,plan=sorted(dp.options)[index]
        steps=dp.work
    elif name=='lifted':
        series,_,steps=trace(table.data)
        _,plan=sorted(series)[index]
    elif name=='greedy':
        if index>1:return derive('fixed2',None,table,0)
        _,plan=greedy(table.data,index==0)
        steps=0
        from factors import actions,plain
        for a in plan:
            steps+=len(actions(k) if index==0 else plain(k))
            k-=a[0].bit_count()
    else:
        bits={'fixed2':1,'fixed4':2,'fixed8':3}[name]
        plan=uniform(k,bits,index==1)
        if index==2:
            # Rotate the first group with respect to the two fixed ends.
            if bits==1:plan=((1<<(k//2),0),)+uniform(k-1,1)
            else:plan=((1,0),)+uniform(k-1,bits,True)
        steps=len(plan)
    return plan,steps


def propose(module,top,assets,net,index):
    graph=rtl.models.Compiler(module,1).run()
    chosen,work=choose(graph)
    stats=dict(cuts=work,regions=len(chosen),visits=0,lanes=0,mode=index)
    info=dict(method=assets['method'],stats=stats,seed_graphs=[list(graph.score())])
    if not chosen:return None,dict(info,error='no supported steering region')
    plans=[]
    for reg in chosen:
        plan,count=derive(assets['method'],net,reg.table,index)
        stats['visits']+=count
        stats['lanes']+=reg.table.width
        plans.append(plan)
    dst=splice(graph,chosen,plans)
    info.update(graph=list(dst.score()),candidate=digest(dst.binary()),decisions=plans)
    if dst.binary()==graph.binary():return None,dict(info,error='no graph change')
    return dst.verilog(top,module['ports']).encode(),info


class Runner(visible.Runner):
    def __init__(self,policy):
        self.steering=policy.startswith('bus:')
        if self.steering:
            self.net,self.assets=load(policy[4:])
            self.meta={'steering':self.assets}
        else:super().__init__(policy)

    def prepare(self,cfg):
        if not self.steering:return super().prepare(cfg)
        check(cfg['frontier']==self.assets and cfg['algorithm']==rtl.code() and code()==self.assets['code'],
              'changed steering plan')
        return {}

    def propose(self,cfg,module,top,history):
        if not self.steering:return visible.Runner.propose.__wrapped__(self,cfg,module,top,history)
        self.prepare(cfg)
        index=('preferred','compiler','program').index(cfg['cross'])
        check(index==len(history),'proposal order')
        return propose(module,top,self.assets,self.net,index)


Runner.propose=bounded.guard(Runner.propose,cpu,PROPOSAL_CPU)


def optimize(source,top,directory,*,policy='axial',contract=None,attempts=1,benchmark=False,platform=None):
    check(threading.current_thread()==threading.main_thread(),'main process required')
    with patch.object(rtl,'Runner',Runner):
        return rtl.optimize(source,top,directory,policy='bus:'+policy,contract=contract,
                            host='analytic',attempts=attempts,benchmark=benchmark,
                            platform=platform,best_of_eight=True)


def replay(source,top,previous,directory,*,contract=None,benchmark=False,platform=None):
    """Reject any downgrade of the eight-map comparator on replay."""
    src=bytes(source)
    prev=Path(previous)
    try:
        info=json.loads((prev/'report.json').read_bytes())
        check(info['best_of_eight'] is True and info['accepted'] is True and
              info['require_route'] is (platform is not None) and info['benchmark'] is benchmark,
              'contract changed')
        check(info['result']==info['best']['result'] and info['best']['accepted'] is True,
              'unbound winner')
        check(set(info['references'])==set(rtl.MAPS),'missing comparisons')
        check(info['tools']==rtl.environment(),'tool environment')
        results=info['evidence']['independent']
        check(info['best']['area']==results['result_impl']['area'] and
              info['best']['slack']==results['result_impl']['slack'],'reported measurements changed')
    except Exception as error:
        d=Path(directory)
        d.mkdir(parents=True,exist_ok=False)
        (d/'result.v').write_bytes(src)
        data=dict(top=top,source=digest(src),accepted=False,result=digest(src),reason=rtl.reason(error))
        rtl.write(d/'report.json',data)
        return src,data
    return rtl.replay(src,top,prev,directory,contract=contract,benchmark=benchmark,platform=platform)


def compare(args):
    with patch.object(tournament,'Runner',Runner):
        return tournament.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',action='store_const',const=CONTRACT,dest='contract')
    p.add_argument('--route',type=Path,dest='platform')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--policy',default='axial')
    p.add_argument('--attempts',type=int,default=1)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    kw=dict(contract=a.contract,platform=a.platform,benchmark=a.benchmark)
    data=a.source.read_bytes()
    if a.replay:
        body,res=replay(data,a.top,a.replay,a.directory,**kw)
    else:
        body,res=optimize(data,a.top,a.directory,policy=a.policy,attempts=a.attempts,**kw)
    print(res['accepted'],res['reason'],digest(body))
