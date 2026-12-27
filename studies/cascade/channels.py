"""Local polarity, dependence and load features for the entire construction space.

The unit of inference is a possible equation, before a circuit exists.
Group IDs are ranks within a single input. They are only used to pool
similar structures or intervene on repeated sites, never as features.
"""
from encode import (pack_chart,inflate,code as encoding,spec,connect,verify,load,config,
                    Counter,np,ints,pack,unpack,raw,sha,Path,require,json,math,time,resource,
                    argparse,sqlite3,WIDTH)
from collections import defaultdict
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+encoding().encode())


EDGE=10
EXTRA=19


def features(c,rec):
    flow=inflate(rec)
    outputs=Counter(c.out)
    u=c.u
    @lru_cache(None)
    def probability(q):
        if q<=1:return float(q)
        _,x,y=u.split(q)
        return .5*(probability(x)+probability(y))
    x=[]
    e=[]
    group_table={}
    classes=[]
    for i,wire in enumerate(c.order):
        deps=u.dep[wire>>1]
        n=deps.bit_count()
        pr=probability(wire)
        for k,arc in enumerate(c.candidates[wire]):
            j=int(flow.cols[i]+k)
            require(j==len(x) and flow.rows[j]==len(e) and flow.local[j]==arc.local,'arc mismatch')
            phase,op,terms=arc.tag
            pair=defaultdict(list)
            hist=np.zeros(8)
            for a,b in terms:
                for signal,other in ((a,b),(b,a)):
                    if signal<=1:continue
                    key=signal&~1
                    pair[key].append((signal,other))
                    hist[(signal&1)+2*(key in c.pin)+4*(other==1)]+=.5
            # Count uses, phase, product versus wire-only, position,
            # relative support and output demand for every input.
            summary=[]
            for key in arc.inputs:
                ui=u.dep[key>>1]
                w=ui.bit_count()
                left=(ui>>arc.pivot)==0
                inputs=pair[key]
                neg=sum(a&1 for a,b in inputs)
                bare=sum(b==1 for a,b in inputs)
                used=len(inputs)
                summary.append((left,min(4,w),key in c.pin,used,neg,bare))
            # Group repeated local predicates by relative arity and
            # polarity. Never concatenate traces from different designs.
            repeat=(op,phase,tuple(sorted(summary)),int(wire in outputs),int(wire^1 in outputs))
            classes.append(group_table.setdefault(repeat,len(group_table)))
            for t in range(flow.rows[j],flow.rows[j+1]):
                key=c.order[flow.dep[t]]
                require(key in pair,'request missing')
                ui=u.dep[key>>1]
                inputs=pair[key]
                pos=sum(not (a&1) for a,b in inputs)
                ne=len(inputs)-pos
                e.append([pos/2.,ne/2.,int(pos and ne>0),sum(b==1 for a,b in inputs)/2.,
                          sum(b>1 and b&1 for a,b in inputs)/2.,ui.bit_count()/n,
                          int(ui>>arc.pivot==0),key in outputs,key^1 in outputs,probability(key)])
            require(flow.rows[j+1]==len(e),'inconsistent requests')
            x.append([*hist,pr,min(pr,1.-pr)*2,outputs[wire]>0,outputs[wire^1]>0,
                      sum(q[3]>1 for q in summary)/3.,sum(0<q[4]<q[3] for q in summary)/3.,
                      sum(q[3]>q[5] for q in summary)/5.,sum(min(4,q[1]) for q in summary)/15.,
                      any((a^1,b^1) in terms or (b^1,a^1) in terms for a,b in terms),
                      n in (2,3),min(n/16.,2.)])
    ex=np.array(x,np.float32)
    edges=np.array(e,np.float32).reshape(-1,EDGE)
    require(ex.shape==(flow.m,EXTRA) and edges.shape==(len(flow.dep),EDGE),'channels')
    return dict(extra=ex,edges=edges,classes=ints(classes))


def view(c):
    r=pack_chart(c)
    return {**r,**features(c,r)}


def header(book):
    return dict(encoding=spec(book),channels=code())


def gather(a):
    book=load(a.book)
    d=connect(a.data)
    verify(d,spec(book))
    out=connect(a.out,header(book))
    totals=Counter()
    for part in a.parts:
        for i,row in enumerate(book['parts'][part][:a.limit]):
            parent=row['digest']
            if i%a.lanes!=a.lane:continue
            saved=out.execute("select parent,cpu,wall,report from sample where fold=? and idx=?",
                         (part,i)).fetchone()
            if saved:
                name,dt,elapsed,report=saved
                require(parent==name,'parent')
                record=json.loads(report)
            else:
                tick=time.process_time()
                start=time.monotonic()
                info,blob=d.execute("select report,arrays from sample where fold=? and idx=? and parent=?",
                                   (part,i,parent)).fetchone()
                note=json.loads(info)
                if not blob:
                    data=None
                    record=note
                else:
                    c=config(row)
                    require(note['chart']==c.signature(),'different program')
                    r=features(c,unpack(blob))
                    data=pack(r)
                    record=dict(signature=note['chart'],base=sha(blob),arcs=len(r['extra']),
                                edges=len(r['edges']),classes=len(set(r['classes'])))
                dt=time.process_time()-tick
                elapsed=time.monotonic()-start
                with out:out.execute('insert into sample values(?,?,?,?,?,?,?)',
                                  (part,i,parent,dt,elapsed,raw(record),data))
            totals.update(cpu=dt,wall=elapsed,n=1)
            if 'reason' in record:totals['unavailable']+=1
            else:totals.update({k:record[k] for k in ('arcs','edges','classes')})
            if i in (0,1) or i%100==99:print(part,i,dict(totals),flush=True)
    print('total',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--parts',nargs='+',choices=['train','selection'],default=['selection','train'])
    for k,v in dict(lanes=1,lane=0,limit=1511).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.lane<a.lanes and a.limit>0,'invalid range')
    gather(a)
