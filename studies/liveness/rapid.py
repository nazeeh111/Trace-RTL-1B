"""Use exact integer products via CPU binary32 in the bounded contest."""
from compare import (contest,Path,HERE,sys,contextmanager,subprocess,json,raw,
                  argparse,patch,require)
from copy import copy


@contextmanager
def start(a):
    cmd=[sys.executable,str(HERE/'exact.py'),a.writer,'--file',str(a.file),
         '--precision',a.precision,'--beam',str(a.beam),'--limit',str(a.limit),
         '--extra',str(a.extra),'--cache',str(a.cache)]
    if a.shards:cmd.extend(['--shards',str(a.shards)])
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
        def take():
            line=p.stdout.readline()
            require(bool(line),'decoder failed')
            return json.loads(line)
        hello=take()
        def solve(tasks):
            if not tasks:return dict(out={},cpu=0.,stats={})
            require(len(tasks)<=512,'question limit')
            p.stdin.write(raw(tasks)+b'\n')
            p.stdin.flush()
            answer=take()
            require(set(tasks)==set(answer['out']),'incomplete response')
            return answer
        try:yield hello,solve
        finally:
            p.stdin.close()
            require(p.wait()==0,'decoder failed')


def run(a):
    before=copy(a)
    a.shards=None
    with patch.object(contest,'client',lambda _:start(before)):
        contest.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','out'):p.add_argument(k,type=Path)
    p.add_argument('writer',choices=('off','parent','permuted','current'))
    p.add_argument('--file',type=Path,required=True)
    p.add_argument('--shards')
    p.add_argument('--precision',default='int8',choices=['int8'])
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    p.add_argument('--style',default='steady',choices=['shuffle','free','blank','steady'])
    p.add_argument('--encoding',nargs='+',default=['cofactor','polynomial','binary'])
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=3,limit=10,extra=0,cache=128,budget=6,inputs=8,start=1408,end=1472,chunk=4).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

