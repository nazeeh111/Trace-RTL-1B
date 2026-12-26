"""Run the pinned panel with a preemptive guard on CPU-bound proposals.

The frozen evaluator rejects over-budget results on return and includes child
CPU time. Also preempt a runaway Python search even when it never returns.
The outer checker remains authoritative for children and native extensions.
Linux only. The wrapper runs on the main thread in its own process.
"""
import functools
from pathlib import Path
import runpy
import signal
import sys

PANEL = Path(__file__).resolve().parents[1] / 'forge' / 'evaluation'


class _Preempt(BaseException):
    """Exit nested retries even if a proposal catches Exception."""


def interruptible(fn, cpu, deadline):
    def interrupt(number, frame):
        left = deadline - cpu()
        if left <= 0:
            raise _Preempt
        signal.setitimer(signal.ITIMER_PROF, max(0.001, left))

    if signal.getitimer(signal.ITIMER_PROF) != (0., 0.):
        raise RuntimeError('proposal cannot share a profiling timer')
    previous = signal.signal(signal.SIGPROF, interrupt)
    try:
        interrupt(None, None)
        return fn()
    except _Preempt:
        raise TimeoutError('proposal CPU exhausted inside search') from None
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0.)
        signal.signal(signal.SIGPROF, previous)


def guard(propose, cpu, limit):
    @functools.wraps(propose)
    def bounded(*args, **kwargs):
        caller = sys._getframe(1)
        if (caller.f_code.co_qualname != 'invoke.<locals>.generate'
                or Path(caller.f_code.co_filename).resolve() != PANEL / 'match.py'):
            raise RuntimeError('unexpected call site in pinned evaluation')
        state = caller.f_locals
        absolute = state['t'] + limit - state['spent']
        del caller, state
        return interruptible(lambda: propose(*args, **kwargs), cpu, absolute)
    return bounded


def main():
    sys.path.insert(0, str(PANEL))
    from proof import cpu
    from lock import PROPOSAL_CPU
    from models import Models
    import resynthesis
    for target in (Models, resynthesis):
        target.propose = guard(target.propose, cpu, PROPOSAL_CPU)
    runpy.run_path(str(PANEL / 'match.py'), run_name='__main__')


if __name__ == '__main__':
    main()
