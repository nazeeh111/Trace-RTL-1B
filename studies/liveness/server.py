"""Exchange bounded truth relations and replayed construction programs."""
from policy import Advisor,code as engine,torch,Path,check,sha,raw,json
import pair_server as worker
import argparse,time,sys


def code():return sha(Path(__file__).read_bytes()+(engine()+worker.code()).encode())


def model(a):
    return Advisor(a.file/'base.safetensors',index=a.file/'policy.safetensors',parts=a.shards,
                  mode=a.writer,precision=a.precision,capacity=a.cache)


def run(a):
    start=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    network=model(a)
    tag=dict(code=code(),policy=network.model.metadata,beam=a.beam,limit=a.limit,extra=a.extra,
           cache=a.cache)
    print(raw(dict(cfg=tag,setup=time.process_time()-start)).decode(),flush=True)
    for s in sys.stdin:
        tasks=json.loads(s)
        check(1<=len(tasks)<=512,'request size')
        y=worker.evaluate(network,tasks,a.beam,a.limit,a.extra)
        print(raw(y).decode(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('writer')
    p.add_argument('--file',type=Path,required=True)
    p.add_argument('--shards',type=Path)
    p.add_argument('--precision',default='int8')
    for k,v in dict(beam=3,limit=10,extra=0,cache=96).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
