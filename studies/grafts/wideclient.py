"""Keep the expanded classical solver out of the model interpreter."""
from pathlib import Path
import subprocess,sys,json
from contextlib import contextmanager


@contextmanager
def open_solver(a):
    cmd=[sys.executable,str(Path(__file__).with_name('widebeam.py')),'--limit',str(a.limit),
          '--beam',str(a.beam),'--mode',str(a.mode)]
    if a.extra:raise ValueError('extra requests disabled')
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
        def receive():
            data=p.stdout.readline()
            if not data:raise ValueError('classical worker stopped')
            return json.loads(data)
        def solve(table):
            if len(table)>512:raise ValueError('query cap')
            p.stdin.write(json.dumps(table,allow_nan=False).encode()+b'\n')
            p.stdin.flush()
            result=receive()
            if set(result['out'])!=set(table):raise ValueError('incomplete comparison')
            return result
        try:yield receive(),solve
        finally:p.stdin.close()
        if p.wait()!=0:raise ValueError('classical process failed')
