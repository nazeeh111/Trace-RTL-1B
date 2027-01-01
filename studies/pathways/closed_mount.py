"""Bind complete recovered controller obligations to exact two-rail programs.

The fit-only circuit library contains canonical local signed equations,
with no processor identity or outcomes. Every assignment to a selected
control code is independently rechecked on all data and carry rows.
"""
from pathlib import Path
from dataclasses import dataclass,replace
from types import SimpleNamespace
from collections import Counter
import dispatch_cell as dc
import dispatch_select as search
import closed_template as templates
from closed_template import api,solution,raw,sha,check,MAX_BANK,support

MAX_RETARGET=18
MAX_SEEDS=4
LOOKUP=((1,10,'gate'),(3,6,'gate'),(0,10,'gate'),(2,12,'gate'),(1,5,'both'),(3,9,'both'))


def code():
    sources=[Path(__file__),Path(api.__file__),Path(dc.__file__),Path(search.__file__),
             Path(__file__).with_name('dispatch_query.py')]
    return sha(b''.join(p.read_bytes() for p in sources)+templates.code().encode())


def select(values,bank,limit):
    """Bounded static prescreen. Every scoring arm sees the same sites."""
    keys=dc.domain(values)
    check(1<=len(keys)<=64 and 2<=len(values)<=64,'operation table width')
    goal=(1<<len(keys))-1
    examined=Counter()
    matches=[]
    for index,entry in enumerate(LOOKUP):
        limit()
        law=dc.Law(*entry)
        if any(not dc.options(law,k) for k in keys):continue
        flips=(0,1,2,3)
        scores=search.dictionary(law,flips,keys)
        entries=[]
        for pos,(n,program,tables) in enumerate(bank['entries']):
            covered=0
            for x in tables:covered|=scores[x]
            examined['program_laws']+=1
            if covered!=goal:continue
            w=solution(program)
            q=SimpleNamespace(law=law,words=(0,)*n,flips=flips)
            cost=search.weight(q,w,tables)
            entries.append((cost,pos,q,w,tables))
        examined['compatible']+=len(entries)
        # Retain the compact fitting circuits and the manual fallback.
        best=sorted(entries,key=lambda r:r[:2])
        chosen=best[:2]
        alternative=next((r for r in best if r[1]<bank['hand'] and r not in chosen),None)
        if alternative:chosen.append(alternative)
        elif len(best)>2:chosen.append(best[2])
        for cost,pos,q,w,tables in chosen:
            limit()
            examined['retargeted']+=1
            check(examined['retargeted']<=MAX_RETARGET,'retargeting ceiling')
            check(support(len(q.words),w)==tuple(tables),'bad coverage certificate')
            cell=search.retarget(values,q,w,tables,check_all=True)
            uses=tuple(t[0] for t in cell.codes)
            if len(set(uses))>16:continue
            # Actual setting count and signed input flips are both
            # charged before deciding which templates receive edit trees.
            vectors=[]
            for j in range(cell.n):
                vectors.append(dc.mask(dc.bit(k,j) for k in uses))
            for b in (0,1):vectors.append(dc.mask(dc.bit(t[-1],b) for t in cell.codes))
            literal=sum(dc.literal_cost(x,len(uses),0) for x in set(vectors))
            score=cost[0]+.5*literal+10*int(law.k==3)
            matches.append((score,index,pos,cell))
    matches.sort(key=lambda x:x[:3])
    chosen=[]
    used=set()
    for item in matches:
        if item[2] in used:continue
        used.add(item[2])
        chosen.append(item)
    chosen.extend(v for v in matches if v not in chosen)
    return chosen[:MAX_SEEDS],dict(examined)


@dataclass(frozen=True)
class Mount:
    base:object
    request:object
    rows:tuple
    table:int
    law:int

    def check(self,w,words=None):
        q=self.request
        words=q.words if words is None else tuple(words)
        check(len(words)==len(q.words) and w==w.prune(q.inputs),'changed control domain')
        # Independent scalar verification is in the unflipped pin domain.
        # The full cell check includes every original operand orientation.
        check(api.table(w,q.bits,words,False)==q.expected,'changed response or transfer rail')
        codes=tuple((words[j],*old[1:]) for j,old in zip(self.rows,self.base.codes,strict=True))
        candidate=replace(self.base,program=w,codes=codes).check()
        check(candidate.initial==self.base.initial and candidate.values==self.base.values and
              tuple(x[1:] for x in candidate.codes)==tuple(x[1:] for x in self.base.codes),
              'state or interface drift')
        return candidate


def view(item):
    _,law,table,cell=item
    old=tuple(x[0] for x in cell.codes)
    if len(old)<=16:
        words=old
        rows=tuple(range(len(old)))
    else:
        # The model uses a compact domain. Expansion restores every
        # original opcode, orientation and state semantics. Repetition of
        # the first code is internal to the cost surrogate only.
        used=tuple(dict.fromkeys(old))
        check(1<=len(used)<=16,'too many distinct control words')
        m=1<<max(1,(len(used)-1).bit_length())
        words=used+(used[0],)*(m-len(used))
        rows=tuple(words.index(k) for k in old)
    request=api.request(cell.program,cell.n,words)
    mount=Mount(cell,request,rows,table,law)
    check(mount.check(cell.program)==cell,'incorrect expansion')
    return mount
