"""Use the exact frozen attempt recorder and no external model calls."""
import signal
import sys
import tempfile
import time
from pathlib import Path
from bounded import PANEL, guard, interruptible
from types import SimpleNamespace
sys.path.insert(0,str(PANEL))
from match import invoke, rank
from proof import cpu, digest


def burn():
    while True:
        pass


def check():
    old=signal.getsignal(signal.SIGPROF)
    t=cpu()
    try:
        interruptible(burn,cpu,t+.045)
    except TimeoutError:
        assert .045<=cpu()-t<.5
    else:raise AssertionError('a busy loop escaped')
    assert signal.getsignal(signal.SIGPROF)==old and signal.getitimer(signal.ITIMER_PROF)==(0.,0.)
    assert interruptible(lambda:5,cpu,cpu()+1.)==5
    try:
        interruptible(lambda:1/0,cpu,cpu()+1.)
    except ZeroDivisionError:pass
    else:raise AssertionError('changed exception')
    assert signal.getsignal(signal.SIGPROF)==old and signal.getitimer(signal.ITIMER_PROF)==(0.,0.)
    calls=[]
    def propose(cfg,*args):
        calls.append(cfg)
        if len(calls)==1:
            t=cpu()
            while cpu()-t<.025:pass
            return None,{}
        return burn()
    src=b'module top(input a, output y); assign y=a; endmodule\n'
    runner=SimpleNamespace(propose=guard(propose,cpu,.080))
    def run(path):
        return invoke(path,'mock',src,dict(top='top',id='loop'),{},False,runner,'mock',
                      [dict(method='mock')]*3,dict(request='smoke'),False)
    with tempfile.TemporaryDirectory() as d:
        rows=run(Path(d))
        assert rows[0]['status']=='unchanged'
        assert 'TimeoutError' in rows[1]['reason'] and 'TimeoutError' in rows[2]['reason']
        assert .07999<=sum(v['proposal_cpu'] for v in rows)<.5
        assert not any(v['accepted'] for v in rows)
        assert rank(rows,src,{})['result']==digest(src)
        assert run(Path(d))==rows and len(calls)==2
    print('CPU interruption, cumulative budget, fallback and checkpoint checks passed')


if __name__=='__main__':check()
