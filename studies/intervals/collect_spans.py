"""Independent interventions on suffix sharing and carry paths.

Each decision picks a predecessor of an observable prefix. Unanchored
intervals use one canonical split so that identical subtrees have a
single owner. Two changes deliberately demand the same suffix. A costly
first step may then be recovered in a later step. Check all endpoints
symbolically before pricing any of the graphs.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'arrival'))
from pressure_test import (torch,sha,raw,require,Graph,np,random,math,lab,restore,
    read,library,algebra,base,reference,arm,Bypass,record,cpu,Counter,time,argparse,
    normalize,rebuild,db_open,zlib,gc,json,resource,stamp,validate,outcome,
    cell,measure,code as machinery)
from cutschedule import bypass
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+machinery().encode())


def samples(row,limit=9):
    r=random.Random('carry.edges.2/'+row['digest'])
    n=row['width']-1
    require(n>=9,'short suffix')
    shape=r.choice((0,1,2,3))
    def issued(tag,tree):
        return tag,normalize(tree)
    def generate():
        root=[1]*n
        yield issued('line',Bypass(tuple(root),shape))
        yield issued('brent',bypass(base(n,'bk'),shape))
        # Allocate a subtree for a middle output. The last edit uses
        # exactly that subtree too. Test both changes individually.
        length=r.randint(2,min(6,(n-1)//3))
        start=r.randint(1,n-2*length)
        finish=start+2*length
        if shape==3:
            length=2
            finish=start+4
        mid=(start+length if shape in (0,3) else finish-1 if shape==1 else finish)
        first=root.copy()
        first[mid-1]=mid-start
        second=root.copy()
        second[finish-1]=2*length
        if shape==2:
            # A right spine with the same end cannot share its suffix
            # between distinct endpoints. Use a non-sharing control.
            mid=finish-1
            first=root.copy()
            first[mid-1]=mid-start
        joint=first.copy()
        joint[finish-1]=second[finish-1]
        for tag,t in [('a',first),('b',second),('ab',joint)]:
            yield issued(tag,Bypass(tuple(t),shape))
        # Independent motifs change both reuse and longest path.
        for k in range(limit-5):
            plan=[]
            density=r.choice((.12,.25,.45,.7,.9))
            span=r.choice((2,3,4,6,8,12))
            offset=r.randrange(span)
            for j in range(1,n+1):
                if k%4==0:d=1+(j-1+offset)%span
                elif k%4==1:d=span if (j-offset)%span==0 else 1
                elif k%4==2:d=2**r.randrange(1+int(math.log2(min(j,span))))
                else:d=r.randint(1,span)
                plan.append(min(d,j) if k%4==1 or r.random()<density else 1)
            yield issued('random'+str(k),Bypass(tuple(plan),shape))
    return dict(generate())


def trace(b,w):
    # Describe the donor before scheduling any interventions.
    g,states=record(b,w,base(w-1,'linear'),True)
    fan=Counter(x>>1 for edge in g.gates[g.n+1:] for x in edge)
    edges=[]
    for j,x in enumerate(states):
        y=g.out[j]
        edges.append([g.level[x] if x>=0 else -1,fan[x],g.level[y>>1],fan[y>>1],int(y&1)])
    return dict(pins=edges,score=g.score(),anchor=sha(g.binary()),encoding=b.encoding,
                controls=g.n-2*w)


def put(d,key,out):
    with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(out),6)))


def run(a):
    torch.set_num_threads(1)
    data=read(a.book)
    lib=library()
    cfg=dict(protocol=stamp(),code=code(),dataset=sha(raw(data)),part=a.part,limit=a.limit,
          start=a.start,end=a.end,rtl=a.rtl,labels='isolated' if not a.rtl else 'rtl-subset')
    d=db_open(a.out,cfg)
    z=Counter()
    print(sha(raw(cfg)),flush=True)
    for i in range(a.start+a.lane,a.end,a.stride):
        r=data['parts'][a.part][i]
        h,w=r['digest'],r['width']
        key=(h,a.part,i)
        if d.execute('select 1 from attempts where parent=?',(h,)).fetchone():continue
        start=cpu()
        v=restore(r)
        k=random.Random('carry.cell.1/'+h).randrange(3)
        b,witness=cell(v,w,lib,'free',k)
        screen=trace(b,w)
        plans=samples(r,a.limit)
        graphs={}
        outputs={}
        for name,rec in plans.items():
            g=b.graph(w,rebuild(w,rec))
            t=sha(g.binary())
            graphs[t]=g
            outputs[name]=dict(tree=rec,graph=t,score=g.score())
        require(screen['anchor']==outputs['line']['graph'],'reconstruction')
        nodes=validate(v,w,graphs)
        x=cpu()
        labels=outcome(graphs)
        y=cpu()
        rtl={}
        if a.rtl and (i-a.start)%a.rtl==0:
            rtl={t:measure(lab.verilog(g),'top') for t,g in graphs.items()}
        out=dict(parent=h,index=i,anchor=screen,cell=sha(raw(witness)),outputs=outputs,
            symbolic=nodes,metrics=labels,rtl=rtl,setup=x-start,map_cpu=y-x,rtl_cpu=cpu()-y,
            cpu=cpu()-start,peak=resource.getrusage(0).ru_maxrss)
        put(d,key,out)
        z.update(parents=1,graphs=len(graphs),rtl=len(rtl),cpu=out['cpu'],
            late=sum(p.get('slack',-1)<0 for p in labels.values()))
        print(i,dict(z),out['peak'],flush=True)
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['book','out']:p.add_argument(name,type=Path)
    p.add_argument('--part',default='train',choices=('train','selection'))
    for name,v in dict(start=3200,end=3456,limit=9,rtl=0,stride=1,lane=0).items():
        p.add_argument('--'+name,type=int,default=v)
    a=p.parse_args()
    require(0<=a.lane<a.stride and 5<=a.limit<=24 and a.rtl>=0,'arguments')
    run(a)
