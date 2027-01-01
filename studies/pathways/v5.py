"""Offline INT8 gate writer for fully specified two-output truth tables.

Return checked local constructions and a transcript. No local proposal
constitutes a timing result or authorizes replacing a processor.
"""
from fork_trial import (BASE,Path,decoder,freeze,Plan,solve,order,check,json,sha,raw,
                       cpu,resource,argparse)
from fork_search import Problem
from delta_chain import PARENT
from panel_score import check_program
from dataclasses import asdict

UPDATE=Path(__file__).resolve().parent/'results/v5'
INDEX='1bd107809459c82c0637123a2cb9d106613af8fba55809f04e1794a34a4492e9'


def problem(n,lo,hi):
    check(type(n)==int and 3<=n<=8,'3 to 8 independent input bits required')
    full=(1<<(1<<n))-1
    check(all(type(k)==int and 0<=k<=full for k in (lo,hi)),'invalid truth table')
    ports=tuple(sum(((i>>j)&1)<<i for i in range(1<<n)) for j in range(n))
    allowed=tuple((lo if j&1 else full^lo)&(hi if j&2 else full^hi) for j in range(4))
    return Problem(ports,allowed,full)


def emit(n,sol):
    rows=[f'module proposal(input [{n-1}:0] x, output [1:0] y);']
    names=[f'x[{j}]' for j in range(n)]
    for k,(a,b,t) in enumerate(sol.gates):
        x,y=names[a],names[b]
        expr=f'{x} ^ {y}' if t==4 else ('~' if t&1 else '')+x+' & '+('~' if t&2 else '')+y
        rows.append(f'  wire v{k} = {expr};')
        names.append('v'+str(k))
    for j,idx in enumerate(sol.roots):
        rhs=names[idx//2] if idx>=0 else "1'b0"
        if idx&1:rhs='~'+rhs
        rows.append(f'  assign y[{j}] = {rhs};')
    return '\n'.join(rows+['endmodule',''])


class Writer:
    """Load the complete V3 base, V4 residual and V5 residual once."""
    def __init__(self,parts=BASE/'policy',v4=PARENT,update=UPDATE,capacity=64):
        check(type(capacity)==int and 0<=capacity<=1216,'cache limit')
        freeze()
        self.net=decoder(Path(parts),'v5',v4=Path(v4),update=Path(update),
                         expected=INDEX,capacity=capacity)
        self.plan=Plan(width=64,chunk=8,schedule=(0,)*5)

    def propose(self,n,lo,hi,*,forks_only=False):
        start=cpu()
        p=problem(n,lo,hi)
        tasks=[(p,10)]
        pool,roster,cost=solve(tasks,self.net,'root',self.plan,copies=1)
        programs=pool[0]
        cutoff=roster[0]['initial']
        if forks_only:programs=programs[cutoff:]
        ranked=order(tasks,[programs],None,'cut4',copies=1)[0]
        candidates=[]
        for sol in ranked:
            sol.verify(p)
            check_program(p.inputs,p.allowed,sol.gates,sol.roots)
            code=emit(n,sol)
            candidates.append(dict(rtl=code,sha256=sha(code.encode()),gates=sol.gates,roots=sol.roots,
                       fork=pool[0].index(sol)>=cutoff,checked_assignments=1<<n))
        return dict(inputs=n,functions=[hex(lo),hex(hi)],index=INDEX,
                parameters=self.net.model.metadata['parameters'],plan=asdict(self.plan),
                trace=roster[0],cost=dict(cost),candidates=candidates,
                cpu=cpu()-start,status='proposal' if candidates else 'abstain',accepted=False)


def example():
    # Four pins in little-endian order. Invert b when command is asserted.
    lo=hi=0
    for i in range(16):
        a,b,c,m=(i>>j&1 for j in range(4))
        v=a+(b^m)+c
        lo|=(v&1)<<i
        hi|=(v>>1)<<i
    return 4,lo,hi


def main(a):
    start=cpu()
    check((a.n is None)==(a.lo is None)==(a.hi is None),'supply all three arguments')
    n,lo,hi=example() if a.n is None else (a.n,a.lo,a.hi)
    problem(n,lo,hi)
    api=Writer(a.parts,a.parent,a.update,a.cache)
    info=api.propose(n,lo,hi,forks_only=a.forks_only)
    info.update(total_cpu=cpu()-start,peak_kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(info,indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('n',type=int,nargs='?')
    for key in ('lo','hi'):p.add_argument(key,type=lambda s:int(s,0),nargs='?')
    p.add_argument('--cache',type=int,default=64)
    p.add_argument('--parts',type=Path,default=BASE/'policy')
    p.add_argument('--parent',type=Path,default=PARENT)
    p.add_argument('--update',type=Path,default=UPDATE)
    p.add_argument('--forks-only',action='store_true')
    main(p.parse_args())
