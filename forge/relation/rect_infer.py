"""Bind synthesized private operations and shared predicates into a larger AIG."""
from sheets import opportunities,price,rewrite,table,project,equivalent
from rectangles import Matrix,lane
from collections import Counter

def generate(original,writer,*,width=8,cap=120,maximum=240):
    if not 1<=maximum<=1024 or not 3<=width<=9 or not 1<=cap<=256:
        raise ValueError('broadcast expansion')
    g=original.prune()
    index={}
    groups=[]
    for _,x,cones in opportunities(g,width,cap):
        rows=[]
        for q in cones:
            local,target=table(g,q,x)
            if len(cones)>256 or not 1<=len(local)<=5:continue
            m=Matrix(len(x),len(local),target,len(cones))
            if len(index)>=maximum and m not in index:continue
            rows.append((index.setdefault(m,len(index)),q,x,local))
        if len(rows)>1:groups.append(rows)
    tasks=list(index)
    previous=writer.statistics.copy()
    answers=writer.programs(tasks)
    stats=writer.statistics-previous
    options=[]
    for rows in groups:
        population=[]
        for k,q,x,y in rows:
            if answers[k] is None:continue
            item=lane(tasks[k],answers[k],q,x,y)
            if item.gain>=0:population.append(item)
        if len(population)<2:continue
        project(population,{})
        inner=frozenset().union(*(row.cone.inner for row in population))
        count,depth=price(population,())
        if count<len(inner):options.append((len(inner)-count,depth,inner,population))
    def select(power):
        used=set();active=[]
        summary=Counter()
        for gain,depth,inner,rows in sorted(options,key=lambda q:(-q[0]/len(q[2])**power,q[1])):
            if not used.isdisjoint(inner):continue
            used.update(inner)
            summary.update(banks=1,lanes=len(rows),freed=gain,terms=sum(len(r.terms) for r in rows))
            active.append((rows,()))
        z=rewrite(g,active) if active else g
        return z,summary
    h,summary=min((select(0.),select(.75),(g,Counter())),key=lambda p:p[0].score())
    stats.update(summary)
    if h is not g and not equivalent(g,h):
        stats.update(unverified=1)
        h=g
    stats.update(before=g.score()[0],after=h.score()[0])
    return h,dict(stats)

