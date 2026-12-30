"""Lower a shift-aware control program into the original processor interface.

Require proof for every output after attaching tails, aliases and gathers.
An unsupported coordinate system or stateful flag bundle must fall back.
"""
from operators import require,sha,Moves,join
from unittest.mock import patch


def identify(rec,taps):
    task=rec.subject.primary
    if taps or not any(row.move for row in task.rows):return
    width=len(task.word.c.result)
    if not 4<=width<=64 or width&(width-1) or not 2<=len(task.rows)<=128:return
    shift=getattr(task.word,'overshift',None) or [None]*len(task.rows)
    kinds=[]
    halved=[]
    high=[]
    for row,narrow,rule in zip(task.rows,task.narrow,shift,strict=True):
        move=row.move
        if not move:
            kinds.append(0)
            halved.append(False)
            high.append(())
            continue
        if (move.source,move.count)!=(0,1) or move.method not in ('zero','sign'):return
        if (not move.direction) and move.method=='sign':return
        op=3 if move.method=='sign' else (2 if move.direction else 1)
        if rule and (narrow or bool(rule[1])!=(op==3)):return
        kinds.append(op)
        halved.append(bool(narrow))
        high.append(tuple(rule[0]) if rule else ())
    z=Moves(tuple(kinds),tuple(halved),tuple(high))
    z.guard(width)
    return z


def finalize(task,ctrl,buses,ys):
    g=ctrl.g
    if any(task.high):
        on=ctrl.signal(task.high)
        ys[1:]=[g.OR(on,v) for v in ys[1:]]
    if any(task.narrow):
        on=ctrl.signal(task.narrow)
        h=len(ys)//2
        ys[h:]=[g.MUX(on,v,ys[h-1]) for v in ys[h:]]
    gather=getattr(task.word,'projections',())
    if any(gather):
        for j,v in enumerate(ys):
            part=ctrl.choose(row[j] if row is not None else 0 for row in gather)
            ys[j]=g.OR(v,part)
    return ys


def whole(rec,moves,cell,layout,cuts,mode):
    import adapt_word
    # Carry alignment belongs to the arithmetic cell. A shift's sign,
    # data and count use the original normalized operands before alignment.
    buses=[]
    original=adapt_word.roles
    def operands(ctrl,words,task,ref):
        require(not buses,'multiple input sites')
        buses.extend(words)
        return original(ctrl,words,task,ref)
    class Compound:
        def render(self,ctrl,words,tree,policy,extra):
            # A move has a defined result from the recurrence now.
            # There is no reason to mask those rows a second time.
            gates=tuple(1 if d else g for d,g in zip(moves.kind,extra,strict=True))
            return join(ctrl,buses,words,cell,tree,moves,cuts,mode,extra=gates)[0]
    # adapt_word.emit retains all original control selection, output
    # aliases and unrelated cones. The movement has been implemented.
    with patch.object(adapt_word,'output_adjust',finalize),patch.object(adapt_word,'roles',operands):
        return adapt_word.emit(rec,Compound(),layout,'reverse')


def transplant(rec,moves,cell,layout,cuts,mode):
    from cpu_scan import verify,rtl
    graph,shared=whole(rec,moves,cell,layout,cuts,mode)
    proof=verify(rec.subject,graph)
    text=rtl(rec.subject,graph)
    return text,dict(proof=proof,outputs_shared=len(shared),graph=graph.score(),
              candidate=sha(graph.binary()),seed_graphs=[rec.subject.g.score()])
