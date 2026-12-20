"""Generate a single program by recursively choosing signed definitions.

All decisions concern functions in the same SAT class. A comparison has
access to the original contexts of the two fanin choices. It does not see
a technology map, STA report or evaluation of a new proposal.
"""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json,sys,math
from assemble import ROOT,build,flow,realize,abc,sha
from phase.frontier import profile,alternatives,np
from duel import Duel

class Rivalry:
    def __init__(self,judge):
        self.judge=judge
        self.bank=defaultdict(lambda:defaultdict(list))
        self.count=0
    def add(self,pool,graph):
        table=pool.models[self.count]
        if len(table)!=len(graph.gates):raise ArithmeticError('index mismatch')
        self.count+=1
        feat,ref=profile(graph)
        for k,op,j in alternatives(graph,table):
            if op not in pool.candidates[k]:raise ArithmeticError('missing definition')
            self.bank[k][op].append((feat[j],ref[j]))
    def decide(self):
        # Multiple fanout contexts may exist for a definition. Represent
        # it by a real observation near the middle of its typed cost range.
        rows=[];costs=[];lhs=[];rhs=[];keys=[];total=Counter()
        for k,choices in self.bank.items():
            if len(choices)<2:continue
            indices=[]
            for op,variants in sorted(choices.items()):
                f,base=sorted(variants,key=lambda z:z[1][1])[len(variants)//2]
                indices.append(len(rows))
                keys.append((k,op));rows.append(f);costs.append(base)
            for a,b in combinations(indices,2):
                lhs.append(a);rhs.append(b)
                total[a]+=1;total[b]+=1
        if not lhs:return {},dict(competitive=0,comparisons=0)
        costs=np.asarray(costs)
        if isinstance(self.judge,str):
            mode={'nodes':0,'typed':1,'virtual':2}[self.judge]
            delta=np.log((costs[lhs,mode]+.55)/(costs[rhs,mode]+.55))
        else:
            delta=self.judge.predict(np.asarray(rows),costs[:,1].copy(),lhs,rhs)
        margins=Counter()
        flips=0
        for i,j,d in zip(lhs,rhs,delta,strict=True):
            d=float(d)
            if not math.isfinite(d):raise ArithmeticError('bad margin')
            flips+=int(d*(costs[i,1]-costs[j,1])<0)
            # A comparable relative advantage should have the same scale
            # in a two-way and a multi-way competition.
            e=.50*math.tanh(1.7*d)
            margins[i]+=e;margins[j]-=e
        rank={keys[k]:margins[k]/(total[k]+1) for k in range(len(keys))}
        return rank,dict(competitive=len(keys),comparisons=len(lhs),opposes_typed=flips)

def extract_one(pool,judge,blend,strength,penalty):
    priority,info=judge.decide()
    plan=flow(pool,blend,rounds=5,penalty=penalty,prior=priority,strength=strength)
    h,illegal=realize(pool,plan)
    if illegal:raise ArithmeticError('cycle')
    counts=Counter();chosen=[]
    for k,op in sorted(plan.items()):
        counts.update(pool.candidates[k][op][3])
        if (k,op) in priority:chosen.append((k,op,round(priority[k,op],7)))
    info.update(reached=len(chosen),assigned=len(plan),outside_largest=len(plan)-max(counts.values(),default=0),
                overlap=dict(sorted(counts.items())),size=h.score(),blend=blend,penalty=penalty,strength=strength,
                plan=sha(json.dumps(chosen,separators=(',',':')).encode()))
    return h,info

def weave(mod,top,guard,word,prices,judge,*,beam=12,limit=18,strength=1.35,
          cycles=2,blend=.6,penalty=.1,abc_id=1):
    if (not 1<=cycles<=4 or not 0<=strength<=2 or not 0<=blend<=1 or not 0<=penalty<=2
            or abc_id not in range(4)):raise ValueError('budget')
    pool,items,obs=build(mod,guard,word,prices,beam=beam,limit=limit)
    try:
        table=Rivalry(judge)
        for _,g in items:table.add(pool,g)
        reports=[]
        for i in range(cycles):
            selected,info=extract_one(pool,table,blend,strength,penalty)
            reports.append(info)
            if i==cycles-1:break
            # Feedback from the generated circuit enters the next decision.
            # There is no final selector over either seeds or intermediate DAGs.
            additions=[selected,abc(selected,1 if i%2==0 else 3)]
            for suffix,(h,(_,_,cost)) in enumerate(zip(additions,prices.batch(additions),strict=True)):
                hits=pool.insert(h,f'new-{i}-{suffix}',cost)
                if hits!=len(h.out):raise ArithmeticError('unverified extraction')
                table.add(pool,h)
        result=abc(selected,abc_id)
        code=result.verilog(top,mod['ports']).encode()
        return code,dict(approach='weave',stats=reports,seed_graphs=len(items),beam=beam,limit=limit,
                         candidate=sha(code),graph=result.score(),pool=pool.report())
    finally:pool.close()
