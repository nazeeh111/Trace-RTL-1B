"""The two edits from training example 346, in construction and evaluation order."""
from program import GATES,Relation,Task,library,load,restore,require,equivalence,argparse,Path,sha,raw
from rollout import options
from workloads import Rule,local


def evaluate(sequence,t):
    v=[(t>>j)&1 for j in range(3)]
    for i in reversed(sequence):
        g=GATES[i]
        v[g.out]=g.evaluate(v)
    return tuple(v)


def check():
    seq=(213,9)
    for i in range(8):
        u,v,w=[(i>>j)&1 for j in range(3)]
        p,q,z=evaluate(seq,i)
        require((p,q,z)==(u|(1-w),v,v|(1-w)),'algebra')
        require(p or z==q,'image')
    print('image',sorted(set(evaluate(seq,x) for x in range(8))))
    lib=library()
    r=load(Path(__file__).resolve().parents[1]/'invent/parents46.json.gz')['parts']['train'][346]
    task=Task(Relation(restore(r),options(r)),lib)
    path=[(),(213,),(9,),seq,seq[::-1]]
    y,_=task.run(path)
    pool={}
    for s,row in zip(path,y,strict=True):
        b=task.lower(s,row)
        g=b.graph(r['width'],'bk')
        h=sha(g.binary())
        print(s,h[:12],g.score(),int(row[0]))
        pool[h]=g
    require(len(pool)==5 and equivalence(r,pool)>0,'forward check')
    for style in ('steady','blank','free'):
        add=Rule(0,150,232,0,0)
        query=Task(Relation((add,local(0)),style),lib)
        x,_=query.run([(),seq])
        require(x[0,0]>=0 and x[1,0]<0,'addition should be impossible')
    print('full addition excluded under both carry codings')


if __name__=='__main__':check()
