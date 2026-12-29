"""Independent batch decoder. Signed inputs and relation masks only."""
from plans import STUDY,SPARSE,confirm,raw,digest,check,Path
from types import SimpleNamespace
import json,sys,time,resource
sys.path.insert(0,str(STUDY/'liveness'))
from exact import accelerated,server,torch
from policybeam import search,Problem
from guidance import build,visits


def run(data):
    t=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,needs=confirm(data)
    mode=cfg['variant'][-1]
    params=cfg['budget']
    beam=data['beam']
    limit=data['limit']
    check(1<=beam<=params['beam'] and 0<=limit<=params['limit'],'search budget')
    rows=data['rows']
    check(1<=len(rows)<=384,'batch size')
    queries=[]
    for x,y,m,k in rows:
        check(0<=k<=limit and 2<=len(x)<=12 and 1<=m.bit_length()<=256,'size')
        queries.append((Problem(tuple(x),tuple(y),m),k))
    if mode in SPARSE:
        folder=Path(needs['base']['path']).parent
        parts=data['locations'].get('prior' if mode=='parent' else 'parts')
        model=server.model(SimpleNamespace(writer=mode,file=folder,shards=parts,cache=params['cache'],
                                           precision=params['precision']))
        meta=model.model.metadata
        check(meta['base']==needs['base']['sha'] and meta['mode']==mode and
              meta['precision']=='int8','wrong policy')
        if mode!='off':check(meta['index']==needs['index']['sha'],'different routing')
    else:
        check(mode=='contract','unknown gate rule')
        model,meta=build(mode)
    with accelerated():solutions,expanded,stats=search(queries,model,beam,0)
    items=[]
    for (problem,cap),group in zip(queries,solutions,strict=True):
        out=[]
        for z in group:
            check(len(z.gates)<=cap and z.verify(problem),'invalid output')
            out.append([z.gates,z.roots])
        items.append(out)
    routes=visits(model)
    confirm(data)
    stats=dict(metrics=dict(stats),inference=dict(model.stats),experts=len(routes),states=sum(routes.values()),
            hash=digest(raw(items)),cpu=time.process_time()-t,peak=resource.getrusage(0).ru_maxrss)
    return dict(result=items,expanded=list(map(int,expanded)),stats=stats)


if __name__=='__main__':print(raw(run(json.load(sys.stdin))).decode())

