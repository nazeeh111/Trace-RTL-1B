"""Serve the same signed policies while switching only expert projections."""
import pair_server as server
from fast_policy import build,code as cached
from pair_server import Path,raw,sha,check


def code():return sha(Path(__file__).read_bytes()+(cached()+server.code()).encode())


def run(a):
    torch=server.torch
    torch.set_num_threads(1)
    torch.manual_seed(419)
    t=server.time.process_time()
    model,assets=build(server.program(a.name))
    if a.name in ('conditional','disabled','permuted','quantized'):
        model.model.capacity=a.cache
    cfg=dict(engine=code(),policy=a.name,assets=assets,beam=a.beam,limit=a.limit,extra=a.extra,
              cache=a.cache)
    print(raw(dict(cfg=cfg,setup=server.time.process_time()-t)).decode(),flush=True)
    for s in server.sys.stdin:
        tasks=server.json.loads(s)
        before=getattr(model.model,'loads',0)
        rec=server.evaluate(model,tasks,a.beam,a.limit,a.extra)
        rec['loads']=getattr(model.model,'loads',0)-before
        print(raw(rec).decode(),flush=True)


if __name__=='__main__':
    p=server.argparse.ArgumentParser()
    p.add_argument('name',choices=['quantized','conditional','disabled','permuted','contract','support',
                                                    'ordered','wide','early','coverage'])
    p.add_argument('--beam',type=int,default=3)
    p.add_argument('--limit',type=int,default=7)
    p.add_argument('--extra',type=int,default=0)
    p.add_argument('--cache',type=int,default=160,choices=range(0,193))
    run(p.parse_args())
