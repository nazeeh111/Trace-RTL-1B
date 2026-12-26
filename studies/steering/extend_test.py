"""Whole-graph generation smoke test and CEC on opened development inputs."""
import argparse
from networks import Generator,Path,check,load,torch,time,summary,risk,sha,raw
from diagnose import equivalence
from tablegen import write


def main(a):
    torch.set_num_threads(1)
    systems={name:Generator(name,a.root) for name in a.mode}
    for file in sorted(a.directory.glob('*.aig')):
        if a.only and file.stem not in a.only:continue
        g=load(file)
        verified={}
        for label,system in systems.items():
            d=a.out/label
            d.mkdir(parents=True,exist_ok=True)
            out=d/(file.stem+'.json')
            if out.is_file():continue
            options,stats=system.generate(g)
            scores={}
            for name,h in options:
                key=sha(h.binary())
                if key not in verified:verified[key]=equivalence(g,h)
                scores[name]=dict(proof=verified[key],risk=risk(summary(h)),sha=key)
            write(out,dict(model=system.info,original=sha(g.binary()),estimates=scores,
                           risk=risk(summary(g)),stats=stats))
            print(file.stem,label,stats['selected'],len(scores),round(stats['seconds'],3),
                  risk(summary(g)),[(k[5:],v['risk']) for k,v in scores.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('directory','out','root'):p.add_argument(k,type=Path)
    p.add_argument('--mode',nargs='+',default=['analytic'])
    p.add_argument('--only',nargs='*')
    main(p.parse_args())
