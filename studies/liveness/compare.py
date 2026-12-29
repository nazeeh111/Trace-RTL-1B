"""Use the original contest, changing only the isolated inference process."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'microcode'))
import contest
from contest import argparse,require,contextmanager,subprocess,json,raw
from unittest.mock import patch


@contextmanager
def client(a):
    cmd=[sys.executable,str(HERE/'server.py'),a.writer,'--file',str(a.file),
         '--precision',a.precision,'--beam',str(a.beam),'--limit',str(a.limit),
         '--extra',str(a.extra),'--cache',str(a.cache)]
    if a.shards:cmd.extend(['--shards',str(a.shards)])
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
        def take():
            line=p.stdout.readline()
            require(bool(line),'decoder missing response')
            return json.loads(line)
        init=take()
        def solve(tasks):
            if not tasks:return dict(out={},cpu=0.,stats={})
            require(len(tasks)<=512,'too many queries')
            p.stdin.write(raw(tasks)+b'\n')
            p.stdin.flush()
            answer=take()
            require(set(tasks)==set(answer['out']),'missing cases')
            return answer
        try:yield init,solve
        finally:
            p.stdin.close()
            require(p.wait()==0,'decoder failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','out'):p.add_argument(k,type=Path)
    p.add_argument('writer',choices=('off','parent','permuted','current'))
    p.add_argument('--file',type=Path,required=True)
    p.add_argument('--shards')
    p.add_argument('--precision',choices=('float','bytes','int8'),default='int8')
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    p.add_argument('--style',default='steady',choices=['shuffle','free','blank','steady'])
    p.add_argument('--encoding',nargs='+',default=['cofactor','polynomial','binary'])
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=3,limit=10,extra=0,cache=128,budget=6,inputs=8,start=1408,end=1472,chunk=4).items():
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    shards=a.shards
    a.shards=None
    @contextmanager
    def local(arg):
        from copy import copy
        b=copy(arg)
        b.shards=shards
        with client(b) as c:yield c
    with patch.object(contest,'client',local):contest.run(a)
