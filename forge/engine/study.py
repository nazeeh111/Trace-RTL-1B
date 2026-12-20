"""Collect development trials from normalized circuits (no deployment decisions)."""
import argparse,os,sys,json,subprocess,time,tempfile,resource,itertools
from pathlib import Path
from dataclasses import asdict
from datapath import Datapath,Plan
from predicate import ROOT,Graph
from build import load_model

RECIPES=['','drwsat; dc2; balance; rewrite -z; balance','&get -n; &syn2; &put; dc2; balance',
         'drwsat; resub -K 10; resub -K 12 -N 2; balance; refactor -z; rewrite -z; balance; drwsat']

def abc(g,k):
    if not k:return g
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        (d/'in.aig').write_bytes(g.binary())
        p=subprocess.run(['yosys-abc','-c',f'read_aiger in.aig; {RECIPES[k]}; strash; write_aiger -s out.aig'],
                         cwd=d,timeout=60,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if p.returncode or not (d/'out.aig').exists():raise ValueError('ABC graph error')
        return Graph.load((d/'out.aig').read_bytes(),g.n,len(g.out))

def cpu():
    return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
def run(args,plans,engine=Datapath):
    args.out.mkdir(parents=True,exist_ok=True)
    net=load_model(args.model) if args.model!='none' else None
    for top in args.tops:
        inp=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        for j,plan in enumerate(plans):
            t=cpu()
            try:
                e=engine(inp,plan,net,beam=args.beam)
                g=e.run()
                for k in args.abc:
                    result=abc(g,k)
                    meta=dict(gates=g.score(),result=result.score(),stats=e.g.hist,plan=asdict(plan),cpu=round(cpu()-t,3))
                    obj=args.out/f'{top}_{j*10+k}.v'
                    obj.write_text(result.verilog(top,e.ports))
                    obj.with_suffix('.json').write_text(json.dumps(meta))
                    print(obj.name,*g.score(),*result.score(),meta['cpu'],dict(e.g.hist),flush=True)
            except (ValueError,KeyError,TimeoutError,subprocess.SubprocessError) as err:
                print(top,plan,'skip',str(err),flush=True)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('model')
    p.add_argument('tops',nargs='+')
    p.add_argument('--beam',type=int,default=5)
    p.add_argument('--abc',type=int,nargs='+',default=[1])
    p.add_argument('--scan',action='store_true')
    return p

if __name__=='__main__':
    args=parser().parse_args()
    plans=[Plan()]
    if args.scan:plans+=[Plan(stride=z,orprop=t) for z in [0,1,2,4,8,40] for t in [False,True]]
    run(args,plans)
