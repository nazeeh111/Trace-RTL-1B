"""Use one conditional operand model for both scalar and paired rewrites.

Compress complete care rows only when the retained literal values still
determine the target on every row. The outer solver must still recheck
sampled separator specifications against unrestricted primary inputs.
"""
from collections import Counter
from specification import Problem,Solution,axes
from build import decode as standard,verify,complete,State
from forecast import contracted as solve
import hashlib

def supported(columns,care,positive):
    active=[care]
    negative=care^positive
    for v in columns:
        reduced=[]
        for s in active:
            for g in (s&v,s&~v):
                if g&positive and g&negative:reduced.append(g)
        if not reduced:return True
        active=reduced
    return not active

def lift(task,mode):
    n=len(task.leaves)
    care=task.care
    target=task.target&care
    cols=[x&care for x in task.leaves]
    if mode not in ('zero','free','copy'):raise ValueError('relation coding')
    order=list(range(n))
    if len(order)>8:
        # Prefer earlier divisors, whose ordering the caller supplies.
        # Do not project any inputs if they are jointly indispensable.
        for i in range(n-1,-1,-1):
            trial=[u for u in order if u!=i]
            if supported([cols[u] for u in trial],care,target):order=trial
            if len(order)<=8:break
    count=len(order)
    if not 2<=count<=min(14,20-task.budget):return
    if count<=8:
        mask,signals=axes(count)
        # A zero row in live has no preimage. Such an assignment must
        # never constrain the synthesized code.
        live=[care]
        for u in order:
            live=[s&~cols[u] for s in live]+[s&cols[u] for s in live]
        present=high=0
        for i,block in enumerate(live):
            if not block:continue
            present|=1<<i
            if target&block:
                if block&~target:return
                high|=1<<i
        signals=tuple(v&present for v in signals)
        mask=present
    elif care.bit_length()<=256:
        mask=care;signals=tuple(cols[u] for u in order);high=target
    else:return
    low=mask^high
    valid={'free':(low,high,low,high),'copy':(low,0,0,high),'zero':(low,high,0,0)}
    return Problem(signals,valid[mode],mask),tuple(order)

def lower(task,order,problem,solution):
    sol=solution.verify(problem)
    # Retain only the requested output and its ancestors.
    sol=Solution(sol.gates,(sol.roots[0],-2)).prune(len(order))
    ids=list(order)
    program=[]
    for i,j,op in sol.gates:
        a,b=ids[i],ids[j]
        if b<a:
            a,b=b,a
            if op!=4:op=op//2+2*(op&1)
        ids.append(len(task.leaves)+len(program))
        program.append((a,b,op))
    v=sol.roots[0]
    result=tuple(program),ids[v//2] if v>=0 else -1,v&1
    if not verify(task,result):raise ArithmeticError('scalar translation failed')
    return result

class Guard:
    def __init__(self,model,other=None,*,coding='copy',limit=48):
        self.model=model
        self.other=other
        self.limit=limit
        self.coding=coding
        self.counts=Counter()
        self.decisions=hashlib.sha256()
        self.cache={}
    def separate(self,tasks,beam,seed):
        answers=[];total=0
        for t in tasks:
            key=(t,beam,seed)
            if key in self.cache:
                self.counts['reused']+=1
                answers.append(self.cache[key]);continue
            basic=complete(State(0,tuple(a&t.care for a in t.leaves),(),0.),t)
            if basic is not None and len(basic[0])<=t.budget:
                self.counts['terminal']+=1;answer=basic
            else:
                work=None
                if 2<=t.budget<=14 and self.counts['requests']<self.limit:
                    work=lift(t,self.coding)
                if work is None:
                    self.counts['delegated']+=1
                    if self.other is None:answer=None
                    else:
                        (answer,),cost=standard([t],self.other,beam=beam,seed=seed)
                        total+=cost
                else:
                    self.counts['requests']+=1
                    p,order=work
                    (candidates,),(states,)=solve([(p,t.budget)],self.model,beam=beam,limit=t.budget,seed=seed)
                    total+=states
                    self.counts['expanded']+=states
                    self.counts['removed']+=len(t.leaves)-len(order)
                    answer=lower(t,order,p,candidates[0]) if candidates else None
                    self.counts['solved']+=int(answer is not None)
                    self.decisions.update(repr((answer,states)).encode())
            if answer is not None and not verify(t,answer):raise ArithmeticError('invalid guard program')
            self.cache[key]=answer
            answers.append(answer)
        return answers,total
    def stats(self):
        return dict(self.counts,coding=self.coding,decisions=self.decisions.hexdigest())
