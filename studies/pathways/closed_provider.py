"""Verified local gate edits and internal recoding for an unseen combinational cell.

This API proposes logic. It never accepts modified RTL. Every instruction
index must have defined behavior, including reserved indices. A carry cell
preserves sum and carry-out for both possible incoming carry bits. In that
mode the instruction decoder is shared and cannot depend on carry.

Run closed_example.py for a scalar check and a 32-lane ripple example.
Only the optional learned estimator requires the training environment.
"""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path

import closed_rebind as rb
from two_holes import (Solution,Problem,Builder,check)
from specification import Graph
from lift_word import raw,sha


def guard(x,low,high):
    check(type(x) is int and low<=x<=high,'invalid integer operand')
    return x


def from_signed(inputs,gates,roots):
    """Lower signed-literal gates to canonical numbered-pin instructions.

    Literals -2 and -1 are zero and one. Literal 2*i names node i and
    2*i+1 its complement. A signed gate is ('and'|'xor',left,right).
    Equal inputs, opposite inputs, constants and signed aliases are legal.
    The canonical result uses unsigned operand indices plus a phase code.
    """
    guard(inputs,2,9)
    check(len(gates)<=128 and len(roots)==2,'unsigned shape')
    signals=[2*i for i in range(inputs)]
    mk=Builder(inputs)
    def get(q):
        guard(q,-2,2*len(signals)-1)
        return q if q<0 else signals[q>>1]^(q&1)
    for op,left,right in gates:
        check(op in ('and','xor'),'unknown operator')
        signals.append(mk.put(get(left),get(right),op=='xor'))
    w=mk.finish([get(v) for v in roots])
    # Verify the normalization on every assignment, including all
    # unreachable internal codes. Do not trust an equality shortcut.
    mask,x=rb.axes(inputs)
    y=list(x)
    def read(q):return (y[q>>1] if q>=0 else 0)^(mask if q&1 else 0)
    for op,left,right in gates:
        a,b=read(left),read(right)
        y.append(a&b if op=='and' else a^b)
    check(w.run(Problem(x,(mask,)*4,mask))==tuple(map(read,roots)),'literal mismatch')
    return w


def scalar(program,data):
    """Small interpreter independent of the bit-parallel edit generator."""
    z=list(data)
    for a,b,k in program.gates:
        guard(a,0,len(z)-1)
        guard(b,a+1,len(z)-1)
        guard(k,0,4)
        x,y=z[a],z[b]
        if k==4:v=int(x!=y)
        else:v=int(x!=(k&1) and y!=((k>>1)&1))
        z.append(v)
    def get(q):
        guard(q,-2,len(z)*2-1)
        return (z[q>>1] if q>=0 else 0)^(q&1)
    check(len(program.roots)==2,'two observable outputs required')
    return tuple(get(q) for q in program.roots)


def table(program,bits,words,carry):
    pairs=[]
    for word in words:
        ctrl=tuple(word>>j&1 for j in range(bits))
        u=v=0
        for j in range(8 if carry else 4):
            pins=(j&1,j>>1&1)+((j>>2,) if carry else ())+ctrl
            x,y=scalar(program,pins)
            u|=x<<j
            v|=y<<j
        pairs.append((u,v))
    return tuple(pairs)


def expanded(words,carry):
    if not carry:return tuple(words)
    return tuple(2*q+c for q in words for c in (0,1))


@dataclass(frozen=True)
class Request:
    program:Solution
    bits:int
    words:tuple
    carry:bool
    expected:tuple
    problem:Problem

    @property
    def inputs(self):return self.bits+2+int(self.carry)

    @property
    def identity(self):
        return sha(raw([self.bits,self.carry,self.words,self.expected,self.program.gates,self.program.roots]))


def request(program,bits,words,expected=None,carry=False):
    """Specify *all* operation addresses. No don't-care rows are inferred.

    program is a canonical Solution. Inputs are A, B, optional carry,
    then bits internal controls in little-endian order. words is an
    ordered power-of-two tuple indexed by the external binary opcode.
    expected[op] is (result truth, state truth) in row order A+2B+4C.
    Omitting it freezes the exact current output table.
    """
    guard(bits,1,6)
    check(type(carry) is bool and 2<=len(words)<=16 and not len(words)&(len(words)-1),
          'every external opcode address must be assigned')
    words=tuple(guard(q,0,(1<<bits)-1) for q in words)
    n=2+int(carry)+bits
    check(isinstance(program,Solution) and len(program.gates)<=16,'unsupported circuit')
    wanted=table(program,bits,words,carry)
    if expected is not None:
        targets=tuple(tuple(guard(z,0,255 if carry else 15) for z in pair) for pair in expected)
        check(wanted==targets,'source output mismatch')
    program=program.prune(n)
    portion=8 if carry else 4
    m=(1<<(len(words)*portion))-1
    a,b=(sum(pair[i]<<(j*portion) for j,pair in enumerate(wanted)) for i in (0,1))
    allowed=(m^(a|b),a&~b,b&~a,a&b)
    base=Problem((m//15*10,m//15*12)+(0,)*(n-2),allowed,m)
    p=rb.bind(base,expanded(words,carry))
    check(program.verify(p).run(p)==(a,b) and rb.reference(p)==(a,b),'source table mismatch')
    return Request(program,bits,words,carry,wanted,p)


def feasible(req,rows):
    if not req.carry:return rows
    # The same internal code must work for BOTH incoming carry values.
    # Rows interleave c=0,1 and control-word literal 0 is the carry.
    check(len(rows)==2*len(req.words),'carry dimension')
    valid=[]
    for off,on in zip(rows[::2],rows[1::2],strict=True):
        both=off&(on>>4)
        valid.append(sum(((both>>(8*v))&1)<<(4*v) for v in range(1<<req.bits)))
    return tuple(valid)


@dataclass(frozen=True)
class Proposal:
    request:str
    program:Solution
    words:tuple
    gate:int
    term:tuple
    stale:int
    method:str

    @property
    def identity(self):return sha(raw([self.request,self.program.gates,self.program.roots,self.words]))


def verify(req,proposal):
    """Replay every external instruction, including reserved codes."""
    check(req.identity==proposal.request and len(proposal.words)==len(req.words),
          'proposal is bound to a different instruction table')
    words=tuple(guard(v,0,(1<<req.bits)-1) for v in proposal.words)
    w=proposal.program
    check(w.prune(req.inputs)==w,'noncanonical program')
    if proposal.gate<0:
        check(proposal.gate==-1 and not proposal.term and w==req.program,'bad unedited program')
    else:
        guard(proposal.gate,req.inputs,req.inputs+len(req.program.gates)-1)
        check(len(proposal.term) in (1,4),'invalid replacement')
        cone=[1<<k for k in range(req.inputs)]
        for j,(a,b,k) in enumerate(req.program.gates,req.inputs):
            cone.append(cone[a]|cone[b]|(1<<j))
        def independent(z):
            guard(z,0,len(cone)-1)
            check(not (cone[z]>>proposal.gate&1),'cyclic patch')
        if len(proposal.term)==1:
            literal=guard(proposal.term[0],-2,2*len(cone)-1)
            if literal>=0:independent(literal>>1)
        else:
            a,b,k,inv=proposal.term
            independent(a)
            independent(b)
            check(a<b,'noncanonical replacement')
            guard(k,0,4)
            guard(inv,0,1)
        check(w==rb.rewrite(req.program,req.inputs,proposal.gate,proposal.term),'bad edit witness')
    got=table(w,req.bits,words,req.carry)
    check(got==req.expected,'external instruction table changed')
    p=rb.bind(req.problem,expanded(words,req.carry))
    check(w.verify(p).run(p)==rb.reference(req.problem),'replay disagrees')
    u,v=w.run(req.problem)
    a,b=rb.reference(req.problem)
    check(((u^a)|(v^b)).bit_count()==proposal.stale,'bad counterexample count')
    return dict(request=req.identity,proposal=proposal.identity,expected=got,
                assignment_count=p.mask.bit_count(),old_mismatches=proposal.stale)


def proposals(req,stats=None):
    """Yield legal candidates with no mapping or outcome feedback.

    Unused *internal* codes are free to acquire new meanings. A code can
    be assigned only if its complete result and state tables agree.
    """
    if stats is None:stats=Counter()
    seen={(req.program,req.words)}
    for e in rb.edits(req.problem,req.program,stats):
        domain=feasible(req,e.rows)
        if not all(domain):
            stats['carry_conflicts']+=1
            continue
        for method,words in rb.words_for(req.bits,domain,req.words):
            if (e.program,words) in seen:continue
            seen.add((e.program,words))
            e.repair(req.problem,expanded(words,req.carry))
            proposal=Proposal(req.identity,e.program,words,e.gate,e.term,e.stale,method)
            verify(req,proposal)
            stats['proposals']+=1
            yield proposal


def graph(req,proposal=None,width=4):
    """Construct an AIG with ordered external pins and shared decoder.

    Inputs interleave A_i,B_i from bit 0. Carry-in, when enabled, follows
    the last operand. Binary opcode bits follow it, least significant
    first. Independent cells produce interleaved result and state bits.
    A carry chain emits all result bits and the last carry. No incoming
    carry assumption is made, including at bit zero.
    """
    guard(width,1,64)
    if proposal is not None:verify(req,proposal)
    words=req.words if proposal is None else proposal.words
    w=req.program if proposal is None else proposal.program
    k=len(words).bit_length()-1
    start=2*width+int(req.carry)
    g=Graph(start+k)
    ctrl=[]
    for i in range(req.bits):
        z=[word>>i&1 for word in words]
        for j in range(k):
            z=[g.MUX(2*(start+1+j),a,b) for a,b in zip(z[::2],z[1::2],strict=True)]
        ctrl.append(z[0])
    carry=2*(2*width+1)
    for i in range(width):
        pins=[4*i+2,4*i+4]+([carry] if req.carry else [])+ctrl
        result,carry=w.emit(g,pins)
        g.out.append(result)
        if not req.carry:g.out.append(carry)
    if req.carry:g.out.append(carry)
    return g.prune()


def static(req,pool,width=4):
    """Separate static ordering for at most sixteen output pins."""
    from closed_control import coverage
    check((width+1 if req.carry else 2*width)<=16,'too many outputs for the static estimator')
    return [coverage(graph(req,c,width)) for c in pool]


def learned(req,pool,weights,batch=128):
    """Return estimates only. The learned model covers independent lanes."""
    check(not req.carry and 1<=batch<=256,'model supports independent lanes only')
    import closed_potential as model
    import closed_quotient as features
    import enclose
    import torch
    z,info=model.restore(Path(weights))
    check(info['format']=='int8' and info['epoch']>0,'trained quantized weights required')
    answers=[]
    values=list(pool)
    for i in range(0,len(values),batch):
        items=[]
        for c in values[i:i+batch]:
            verify(req,c)
            p=rb.bind(req.problem,c.words)
            g,_,_=enclose.close_graph(p,c.program,rb.reference(req.problem))
            items.append(features.describe(g) if g is not None else None)
        m=max([1,*[len(x[0]) for x in items if x is not None]])
        n=len(items)
        nodes=torch.zeros((n,m,features.D))
        edges=torch.zeros((n,m,m))
        price=torch.zeros((n,5))
        for j,row in enumerate(items):
            if row is None:continue
            x,e,v=row
            nodes[j,:len(x)]=torch.from_numpy(x).float()
            edges[j,:len(x),:len(x)]=torch.from_numpy(e).float()
            price[j]=torch.from_numpy(v).float()
        with torch.inference_mode():pred=z(nodes,edges,price)
        check(torch.isfinite(pred).all(),'invalid prediction')
        answers.extend(pred.tolist())
    return answers
