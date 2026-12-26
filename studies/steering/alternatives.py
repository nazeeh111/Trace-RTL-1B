"""Estimate how much is lost by sharing a fixed control code across lanes.

Score all candidates on the entire symbolic problem. The optional remapper
is advisory. A record cannot be used to certify a standalone RTL variant.
"""
from quotient import (buckets,compose,guide,word,emit,paint,Path,np,raw,check,revision,sha)
from collect_bus import open_db,cpu,fetch,dump,measured,cfg,read,restore
from oracle import DP,greedy,revision as oracle_version
from routing import Graph
from itertools import islice
import argparse
import time


PROPOSALS=[
    ('together','wire'), ('together','explicit'), ('together','project'),
    ('together','dense'), ('together','spatial'), ('support','wire'),
    ('economy','wire'), ('support','explicit'), ('support','project'),
    ('sharing','dense'), ('support','spatial'),('economy','spatial')]


def version():
    return sha(Path(__file__).read_bytes()+(revision()+oracle_version()).encode())


def summary(g):
    # Cover fanout-free muxes as a single cell, and count residual AIG
    # gates. Share expressions with other consumers only when independent.
    refs=[0]*len(g.gates)
    for a,b in g.gates[g.n+1:]:
        refs[a>>1]+=1
        refs[b>>1]+=1
    for v in g.out:refs[v>>1]+=1
    count=0
    used=set()
    for i in range(len(g.gates)-1,g.n,-1):
        if i in used:continue
        a,b=g.gates[i]
        if a&b&1 and min(a,b)>>1>g.n and refs[a>>1]==refs[b>>1]==1:
            l=g.gates[a>>1]
            r=g.gates[b>>1]
            if any(x^y==1 for x in l for y in r):
                used.update([a>>1,b>>1])
                count+=1
    size,depth=g.score()
    return dict(size=size,depth=depth,mux=count,maxfan=max(refs),
                logic=3*size-2*count,fan=sum(max(0,x-4) for x in refs))


def build(t,base='axial',net=None,methods=PROPOSALS):
    table={}
    cache={}
    solutions={}
    for segmentation,kind in methods:
        groups=buckets(t,segmentation)
        program=[]
        work=0
        for lanes in groups:
            key=lanes,kind
            if key not in table:
                w=word(t,lanes,kind)
                code=(w.data.shape,w.data.tobytes(),kind=='explicit')
                if code not in cache:cache[code]=guide(w,t.inputs,base,net)
                table[key]=cache[code]
            moves,steps=table[key]
            work+=steps
            program.append((lanes,kind,moves))
        name=segmentation+'-'+kind
        if not program:raise ValueError('no output')
        g=emit(t,program)
        dig=sha(g.binary())
        if dig in solutions:
            yield name,dict(solutions[dig],plan=program,expanded=work),None
        else:
            row=dict(plan=program,expanded=work,graph=dig,**summary(g))
            solutions[dig]=row
            yield name,row,g


def risk(row):return row['logic']+row['fan']+row['depth']


def evaluate(t,remap):
    table={}
    graphs={}
    begin=cpu()
    for key,ans,g in build(t):
        table[key]=ans
        if g is not None:graphs[ans['graph']]=g
    first=cpu()
    cache={}
    if remap:
        queue=iter(graphs)
        while todo:=list(islice(queue,min(10,max(1,512//t.width)))):
            terms=measured([graphs[h] for h in todo])
            for h,m in zip(todo,terms,strict=True):
                check(m[0]>0 and -100<m[1]<=2 and len(m[2])==64,'remap')
                cache[h]=m
        for row in table.values():row['mapped']=cache[row['graph']]
    return dict(impl=table,graphs=len(graphs),cpu=first-begin,map_cpu=cpu()-first)


def best(entries,remap):
    original=entries['together-wire']
    if remap:
        valid={k:v for k,v in entries.items() if v['mapped'][1]>=0}
        if not valid or original['mapped'][1]<0:return None,None
        score=lambda v:v['mapped'][0]
    else:
        valid=entries
        score=risk
    which=min(valid,key=lambda k:score(valid[k]))
    return which,1.-score(valid[which])/max(1,score(original))


def main(a):
    book=read(a.book)
    config=dict(compiler=version(),experiment=cfg(book),remap=a.remap)
    db=open_db(a.db,config)
    check(0<=a.lane<a.lanes and a.limit>0,'index')
    initial=cpu()
    start=time.monotonic()
    count=0
    for idx,r in enumerate(book['parts'][a.part][:a.limit]):
        if idx%a.lanes!=a.lane or fetch(db,r) is not None:continue
        t=restore(r)
        entry=evaluate(t,a.remap)
        entry['record']=r
        with db:db.execute('insert into trials values(?,?,?,?)',(r['hash'],a.part,idx,dump(entry)))
        which,gain=best(entry['impl'],a.remap)
        count+=1
        if count<=5 or count%10==0:
            print(a.part,idx,count,r['family'],entry['graphs'],which,round(gain or 0,5),
                  round(cpu()-initial,3),round(time.monotonic()-start,3),flush=True)
    print('finished',count,round(cpu()-initial,4),round(time.monotonic()-start,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--remap',action='store_true')
    p.add_argument('--part',choices=['train','selection'],default='train')
    for k,v in dict(lanes=1,lane=0,limit=1<<20).items():p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
