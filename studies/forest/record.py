"""Instrument exactly one existing solver event without editing its sources.

Replace a unique counter increment with that increment plus a call into
the local recorder. Expand the two local includes in memory. No user
input, generated HDL, paths or model output enter compilation.
"""
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent


def read(name,digest):
    b=(STUDY/name).read_bytes()
    if sha256(b).hexdigest()!=digest:raise ValueError('unexpected native source '+name)
    return b.decode('ascii')


def splice(b,a,c):
    if b.count(a)!=1:raise ValueError('unexpected source marker')
    return b.replace(a,c)


def generate():
    solver=read('grafts/packed256.cpp','8a238da84a82c91336d8297b88b760cbc5f871ede80f8f2efabbb8f792266d26')
    obs=read('outcomes/scout.cpp','4ccfc2020a0b943bdb566fffd09a38e9ddde9aa7f55bc2f95918ccbe25c791db')
    drive=read('outcomes/drive.cpp','fd127f3ec61679afa9bc668e19819286f26778bd8e681b687343b7de79ecf120')
    x=splice(solver,'struct Target {',(HERE/'sink.inc').read_text()+'\nstruct Target {\n    Sink *sink=nullptr;')
    x=splice(x,'tally[4]++;','tally[4]++;\n        if(sink)sink->record(s,n,t,live,a,b,cost);')
    y=splice(obs,'#include "../grafts/packed256.cpp"',x)
    return splice(drive,'#include "scout.cpp"',y)+'\n'+(HERE/'collect.inc').read_text()


if __name__=='__main__':print(generate())

