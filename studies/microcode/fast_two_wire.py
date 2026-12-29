"""Batch runner using the cached signed-policy runtime."""
import two_wire as study
from two_wire import Path,argparse,contextmanager,subprocess,sys,raw,require,json
from unittest.mock import patch


@contextmanager
def client(name,beam=3,limit=7,extra=0,cache=160):
    cmd=[sys.executable,str(Path(__file__).resolve().with_name('stream_server.py')),name,
         '--beam',str(beam),'--limit',str(limit),'--extra',str(extra),'--cache',str(cache)]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
        def readone():
            line=p.stdout.readline()
            require(line,'worker terminated')
            return json.loads(line)
        greeting=readone()
        def solve(tasks):
            if not tasks:return dict(out={},cpu=0.,stats={})
            require(len(tasks)<=512,'task limit')
            p.stdin.write(raw(tasks)+b'\n')
            p.stdin.flush()
            answer=readone()
            require(set(answer['out'])==set(tasks),'different questions')
            return answer
        try:yield greeting,solve
        finally:
            p.stdin.close()
            p.wait()
        require(p.returncode==0,'failed to close decoder')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','policy','out'):p.add_argument(key,type=Path)
    p.add_argument('name')
    p.add_argument('--arms',nargs='+',default=['static','catalogue','mapping'])
    p.add_argument('--styles',nargs='+',default=['reuse','factor'])
    p.add_argument('--middle',action='store_true')
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=3,limit=7,extra=0,start=0,end=128,maxpins=8,chunk=4).items():
        p.add_argument('--'+k,type=int,default=v)
    with patch.object(study,'client',client):
        study.collect(p.parse_args())
