"""Pure two-function construction from observations. No EDA or incumbents."""
from incidence import restore,Advisor,code as network
import pair_server as server
from stream_server import Path,raw,sha,check,build,code as prior
from sweep import generation,defaultdict,Counter,code as teacher


def code():return sha(Path(__file__).read_bytes()+(prior()+network()+teacher()).encode())


def sweep(tasks,a):
    t=server.time.process_time()
    wall=server.time.monotonic()
    groups=defaultdict(list)
    out={}
    for key,(x,y,m) in tasks.items():
        check(key==sha(raw([x,y,m])),'bad identity')
        groups[len(x)].append((key,server.Problem(tuple(x),tuple(y),m)))
    stats=Counter()
    for n,batch in sorted(groups.items()):
        q=generation([p for k,p in batch],a.limit,a.beam,a.mode)
        for (k,p),(z,v) in zip(batch,q,strict=True):
            if z:server.verify(p,z)
            out[k]=dict(candidates=[dict(gates=z.gates,roots=z.roots)] if z else [],expanded=v[0])
            stats.update(queries=1,solved=int(z is not None),expanded=v[0],trials=v[1],plans=int(z is not None))
    return dict(out=out,stats=dict(stats),inference={},experts={},peak=server.resource.getrusage(0).ru_maxrss,
         cpu=server.time.process_time()-t,wall=server.time.monotonic()-wall)


def load(a):
    if a.name=='sweep':return None,{}
    name=server.program(a.name)
    if a.name=='joint':
        check(a.file,'missing policy')
        name+='@'+a.file
    if a.name!='incidence':
        z,meta=build(name)
        if a.name in ('conditional','disabled','permuted','quantized'):z.model.capacity=a.cache
        if a.name=='joint':meta=dict(policy=a.name,sha=sha(Path(a.file).read_bytes()))
        return z,meta
    src=Path(a.file)
    head,info=restore(src)
    model=None
    aux={}
    if head.cfg['prior']:
        model,aux=build(server.program(a.prior))
        model.model.capacity=a.cache
        if a.prior=='quantized':check(aux==info['meta']['prior'],'inherited weights')
    return Advisor(head,model),dict(checkpoint=sha(src.read_bytes()),prior=aux)


def run(a):
    torch=server.torch
    torch.set_num_threads(1)
    torch.manual_seed(419)
    torch.use_deterministic_algorithms(True)
    t=server.time.process_time()
    model,assets=load(a)
    cfg=dict(engine=code(),policy=a.name,assets=assets,beam=a.beam,limit=a.limit,extra=a.extra,
              cache=a.cache,mode=a.mode)
    print(raw(dict(cfg=cfg,setup=server.time.process_time()-t)).decode(),flush=True)
    for s in server.sys.stdin:
        tasks=server.json.loads(s)
        if model is not None:rec=server.evaluate(model,tasks,a.beam,a.limit,a.extra)
        else:rec=sweep(tasks,a)
        print(raw(rec).decode(),flush=True)


if __name__=='__main__':
    p=server.argparse.ArgumentParser()
    p.add_argument('name',choices=['quantized','conditional','disabled','permuted','contract','support',
                                        'ordered','wide','early','coverage','joint','incidence','sweep'])
    p.add_argument('--file')
    p.add_argument('--prior',choices=['quantized','disabled','permuted','conditional'],default='quantized')
    for k,v in dict(beam=3,limit=10,extra=0,cache=128,mode=0).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

