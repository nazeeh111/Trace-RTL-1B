"""Save the committed prefix if a final two-output cover drops a gate.

A monotone single path may emit a shorter program. All of its executed
steps still count against the generation budget. Recheck the complete
prefix, both outputs, pruning transform, cost and expansion count.
"""
import beam_trial as base
import policybeam
from live import close,sha,Path,check,Solution
from unittest.mock import patch
import argparse


original=base.decode
validate=base.replay
version=base.code


def code():
    return sha(Path(__file__).read_bytes()+version().encode())


def decode(rows,model,width,limit,extra):
    captured={}
    if width==1:
        ids={id(p):k for k,seed,p,w,q in rows}
        def finish(p,signals,values,ops):
            outputs=close(values,p)
            if outputs is None:return
            def bind(v):return (2*signals[v>>1]+(v&1)) if v>=0 else v
            raw=Solution(ops,tuple(map(bind,outputs)))
            a=raw.prune(len(p.inputs)).verify(p)
            if a.gates!=ops:
                key=ids[id(p)]
                check(key not in captured,'second committed path')
                captured[key]=[ops,raw.roots]
            return a
        with patch.object(policybeam,'finish',finish):
            data=original(rows,model,width,limit,extra)
    else:data=original(rows,model,width,limit,extra)
    data['before_pruning']=captured
    return data


def replay(block,rows,width,limit,extra):
    committed=block['before_pruning']
    shortened={}
    total=0
    for k,seed,p,w,q in rows:
        group,steps,cost,program,value=block['rows'][k]
        if width==1 and program and len(program[0])!=steps:
            check(k in committed and 0<=len(program[0])<steps<=limit,'unexplained path length')
            gates,roots=committed[k]
            a=Solution(tuple(map(tuple,gates)),tuple(roots)).verify(p)
            final=Solution(tuple(map(tuple,program[0])),tuple(program[1]))
            check(len(a.gates)==steps and a.prune(len(p.inputs))==final and
                  a.run(p)==final.run(p),'invalid pruning')
            shortened[k]=[group,len(final.gates),cost,program,value]
            total+=steps-len(final.gates)
    check(set(shortened)==set(committed),'extraneous path')
    # Reuse the independent validator on the compact program. Actual
    # charged work and all raw observations remain in the original packet.
    compact=dict(block,rows={**block['rows'],**shortened},
                 decoder=dict(block['decoder'],expanded=block['decoder']['expanded']-total))
    validate(compact,rows,width,limit,extra)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--settings',nargs='+',default=['1x7x0','1x10x0','4x10x0'])
    for k,v in dict(count=512,batch=128,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    with patch.multiple(base,code=code,decode=decode,replay=replay):
        base.run(p.parse_args())


if __name__=='__main__':main()
