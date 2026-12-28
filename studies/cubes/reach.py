"""Profile the frozen earlier 25-block panel as exposed development data.

No circuit is used as training data. Do not interpret subsequent tuning
as an out-of-sample measurement on these processors.
"""
from wordcuts import (module,inspect,Compiler,Path,ROOT,time,sha,digest,raw,require,
                      json,argparse,Counter)


def run(a):
    roster=json.loads((ROOT.parent/'studies/cpu-cases.json').read_bytes())
    cfg=dict(version=sha(Path(__file__).read_bytes()+(Path(__file__).parent/'wordcuts.py').read_bytes()),
             manifest=sha(raw(roster)),width=a.width,budget=a.budget)
    a.out.mkdir(parents=True,exist_ok=True)
    for i,row in enumerate(roster):
        if i%a.lanes!=a.lane:continue
        path=a.out/(row['id']+'.json')
        if path.exists():
            require(json.loads(path.read_bytes())['settings']==cfg,'changed scan')
            continue
        rtl=(a.inputs/row['file']).read_bytes()
        require(sha(rtl)==row['sha256'],'source')
        tic=time.process_time()
        info=dict(parent=row['id'],source=sha(rtl),settings=cfg,cuts=[])
        try:
            top,design=module(rtl)
            comp=Compiler(design)
            g=comp.run()
            cuts,stats=inspect(comp,width=a.width,budget=a.budget)
            info.update(reference=g.score(),gates=sha(g.binary()),stats=stats)
            for cut in cuts:
                info['cuts'].append(dict(index=cut.index,family=cut.family,saving=cut.saving,
                    original=cut.ref.score(),pins=len(cut.pins),ports=len(cut.roots),
                    strategies={j:dict(width=c.width,layers=sum(m>2 for m in c.sizes),key=digest(c))
                                for j,c in cut.alternatives.items()}))
        except (ValueError,KeyError,RecursionError) as exc:info['skip']=type(exc).__name__+' '+str(exc)[:60]
        info['cpu']=time.process_time()-tic
        temp=path.with_suffix('.part')
        temp.write_bytes(raw(info))
        temp.replace(path)
        print(row['id'],info.get('reference'),len(info['cuts']),
             [(v['index'],v['family'],v['saving']-v['original'][0],v['original'][0],
               max(z['layers'] for z in v['strategies'].values())) for v in info['cuts'][:6]],
              info.get('skip',''),round(info['cpu'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    for k,v in dict(width=8,budget=24,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

