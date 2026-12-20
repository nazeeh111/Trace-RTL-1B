"""Development only. Replay paired programs on complete CPU modules."""
from replace import apply
from search import configure,torch
from specification import ROOT
from study import abc,cpu
from compiler import Compiler
from pathlib import Path
import json,argparse,sys,traceback,time
sys.path.append(str(ROOT))
from screen import diagnostic,sha

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    arms=[(name,None if model=='skip' else configure(model),variant) for name,model,variant in args.arm]
    for top in args.tops:
        source=(args.dev/(top+'.v')).read_bytes()
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        t=cpu()
        initial=Compiler(mod,1).run()
        initial=abc(initial,args.initial)
        print(top,'start',initial.score(),round(cpu()-t,3),flush=True)
        report=dict(top=top,source=sha(source),dag=initial.score(),runs=[])
        seen={}
        for name,net,variant in arms:
            path=args.out/f'{top}-{name}.v'
            info=dict(policy=name,contract=variant,hist=[],steps=[])
            t=cpu();s=time.monotonic()
            g=initial
            try:
                if net is not None:
                    for _ in range(args.rounds):
                        mode,_,label=variant.rpartition('/')
                        if mode:
                            from observe import apply as observe
                            call=observe
                            opts=dict(feedback=mode,iterations=args.iterations,samples=args.samples)
                        else:
                            call=apply
                            opts={}
                        g,stats,moves=call(g,net,amount=args.amount,beam=args.width,relation=label,extra=args.extra,**opts,
                                         limit=args.limit,depth=args.depth,cap=args.cap,allow_height=args.height)
                        info['hist'].append(stats);info['steps'].append(moves)
                        if not stats['saved']:break
                z=abc(g,args.finish)
                raw=z.verilog(top,mod['ports']).encode()
                key=sha(raw);path.write_bytes(raw)
                info.update(digest=key,cpu=round(cpu()-t,3),wall=round(time.monotonic()-s,3),edited=g.score(),final=z.score())
                print('built',top,name,info['cpu'],g.score(),z.score(),info['hist'],flush=True)
                if key not in seen:
                    seen[key]=diagnostic(source,raw,top)
                obs=seen[key]
                info['mapped']=obs
                print('test',top,name,key[:8],obs.get('area'),obs.get('slack'),obs['ok'],flush=True)
            except (ValueError,ArithmeticError,IndexError,KeyError) as e:
                if args.debug:raise
                info['error']=str(e)[:90]
            report['runs'].append(info)
            (args.out/f'{top}.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--arm',action='append',nargs=3,required=True)
    p.add_argument('--debug',action='store_true')
    for name,v in dict(amount=160,iterations=3,samples=512,width=4,initial=1,finish=1,cap=8,depth=3,height=2,limit=7,extra=0,rounds=1).items():
        p.add_argument('--'+name,type=int,default=v)
    run(p.parse_args())
