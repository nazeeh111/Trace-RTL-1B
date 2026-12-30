"""Bounded constructors sharing the same extended high-count check."""
from craft import (run as base,HERE,sys,insert,json,receive,redirect_stdout,raw,check)


def propose(data):
    insert('holdout')
    import word_worker
    from overflow import extend
    from emitter import run as writer
    kind=data['kind']
    check(kind in ('writer','panel','delayed','grouped'),'movement policy')
    with extend():
        return (writer if kind=='writer' else base)(data)


if __name__=='__main__':
    data=receive(json.load(sys.stdin))
    with redirect_stdout(sys.stderr):result=propose(data)
    print(raw(result).decode())
