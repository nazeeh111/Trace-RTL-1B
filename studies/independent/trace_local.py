"""Local counterfactual optimizer under the fixed combinational contract.

An unrecognized source, missing proof or missed implementation target
keeps the exact original input. Start a fresh process and use a fresh
directory per request. No remote inference or credentials are needed.
"""
from methods import (Path,composition,engines,Runner,CROSS,ORDER,expression,patch,check,
                     digest,json,ATTEMPTS,argparse,BASE,torch)
from circuit_bus import replay,CONTRACT
import threading

METHODS=tuple(CROSS)+tuple(ORDER)


def optimize(source,top,directory,*,contract=None,policy='plan8',attempts=ATTEMPTS,
             benchmark=False,platform=None):
    """Return Verilog bytes and a proof/report dictionary, keeping all evidence."""
    check(threading.current_thread()==threading.main_thread(),'dedicated main thread required')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Construct a policy string without opening model files. The upstream
    # envelope writes the fallback before model verification and loading.
    spec=expression(policy) if policy in METHODS else 'unavailable-policy'
    with engines(),patch.object(composition.rtl,'Runner',Runner):
        return composition.rtl.optimize(bytes(source),top,directory,contract=contract,
             policy=spec,sites=BASE['sites'],beam=BASE['beam'],limit=BASE['limit'],
             host='analytic',attempts=attempts,benchmark=benchmark,platform=platform,
             best_of_eight=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--route',type=Path)
    p.add_argument('--policy',choices=METHODS,default='plan8')
    p.add_argument('--attempts',type=int,default=ATTEMPTS)
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--nangate45-2ns',action='store_true')
    p.add_argument('--replay',type=Path)
    args=p.parse_args()
    opts=dict(contract=CONTRACT if args.nangate45_2ns else None,
              benchmark=args.benchmark,platform=args.route)
    src=args.source.read_bytes()
    if args.replay:
        out,report=replay(src,args.top,args.replay,args.directory,**opts)
    else:
        out,report=optimize(src,args.top,args.directory,policy=args.policy,attempts=args.attempts,**opts)
    check(out==(args.directory/'result.v').read_bytes() and digest(out)==report['result'],'output changed')
    check(report['accepted'] or out==src,'unsafe fallback')
    print(json.dumps(dict(accepted=report['accepted'],reason=report['reason'],result=digest(out)),sort_keys=True))


if __name__=='__main__':main()
