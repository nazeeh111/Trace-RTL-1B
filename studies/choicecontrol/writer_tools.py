"""Shared runtime helpers for the proposal process and local tournament."""
from contextlib import contextmanager
import signal
import sys
from domain import REPO


def conventional(graph):
    """Sum the analytical signed-cut prices, without a mapper or ledger."""
    folder = str(REPO/'forge/phase')
    if folder not in sys.path:
        sys.path.append(folder)
    from virtual import coverage
    features,_ = coverage(graph)
    return float(features[:,:,0].sum())


class BudgetExceeded(Exception):
    pass


@contextmanager
def budget(seconds):
    def late(*args):
        raise BudgetExceeded()
    if seconds<=1.:
        raise BudgetExceeded()
    old = signal.signal(signal.SIGPROF,late)
    signal.setitimer(signal.ITIMER_PROF,seconds-1.)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_PROF,0.)
        signal.signal(signal.SIGPROF,old)
