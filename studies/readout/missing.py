"""Write the two unbound coordinates under a learned arbitrary readout.

The residual problem is *coupled*. One register remains available as
an input, along with signals used to build that register. A witness for
one new register may invalidate the other. Decode a joint gate program
in the sparse policy process. Validate each program over the original,
uncompressed instruction table before constructing the prefix graph.
"""
from reverse import (sha,raw,require,Program,space,Path,np,read,restore,library,cpu,time,semantic,
              Counter,dataclass,scalar,variable,basis,GATES,op,inspect,code as reversal)
from hidden import Hole,Query,columns,reduce_problem,pack,code as constraints
from archive import PATHS,composition
from types import SimpleNamespace


def code():return sha(Path(__file__).read_bytes()+(reversal()+constraints()).encode())


class Cut(Hole):
    def finish(self,cols):
        target=self.owner
        rel=target.task.rel
        answer=list(cols)
        for j,v in self.steps:
            g=GATES[j]
            answer[g.out]=g.emit([*answer,variable(0),variable(1),scalar(v)],basis(rel.m)[0])
        return inspect(rel,target.task.encoding,target.block.decoder,answer,target.block.witness)

    def allowed(self):
        host=self.owner
        rel=host.task.rel
        value=semantic(self.wires[self.fixed],2,rel.m)
        m,n=self.targets
        result=[]
        for j,index in enumerate(rel.indices):
            k=host.block.witness[index]
            target=int(host.allowed[index,k])
            require(target,'unavailable branch')
            for row in range(4):
                ok=0
                for candidate in range(4):
                    r=[0,0,0,row&1,row>>1,0]
                    r[self.fixed]=value[j]>>row&1
                    r[m]=candidate&1
                    r[n]=candidate>>1
                    for gate,mask in self.steps:
                        g=GATES[gate]
                        r[5]=(mask>>j)&1
                        r[g.out]=g.evaluate(r)
                    a,b,c=r[:3]
                    if target>>(row*8+a+2*b+4*c)&1:ok|=1<<candidate
                require(ok,'no pair')
                result.append(ok)
        return tuple(result)


def openings(task,b,tag):
    x=tag['index']
    seq=PATHS[tag['command']]
    rows,_,projections=task.run([x],[seq])
    row=rows[0]
    require(task.lower(x,seq,row)==b,'reconstruction error')
    rel=task.rel
    terms=row[18::2]
    chosen=row[19::2]
    wires=[task.lib.lower(tuple(int(terms[i]>>(4*j))&15 for i in rel.indices),rel.m)
                 for j in range(3)]
    uses=[]
    for j in reversed(range(len(seq))):
        m=pack((int(chosen[i])>>(3+j))&1 for i in rel.indices)
        uses.append((seq[j],m))
    host=SimpleNamespace(task=task,block=b,allowed=projections[0])
    for k in range(len(uses)+1):
        for fixed in range(3):
            slot=Cut(host,tuple(wires),tuple(uses[k:]),fixed)
            require(slot.finish(wires)==b,'changed context')
            yield slot
        if k<len(uses):
            j,v=uses[k]
            g=GATES[j]
            wires[g.out]=g.emit([*wires,variable(0),variable(1),scalar(v)],basis(rel.m)[0])


def questions(task,b,tag,styles=('reuse','factor'),maximum=8):
    seen=set()
    for slot in openings(task,b,tag):
        masks=slot.allowed()
        for style in styles:
            pair=reduce_problem(masks,columns(slot,style),maximum)
            if pair is None:continue
            signals,q=pair
            key=slot.fixed,slot.steps,signals,q
            if key in seen:continue
            seen.add(key)
            yield Query(slot,style,signals,q)


def program(bundle,method,cap,seed,maximum,allow):
    designs,meta=bundle.act(method,cap,seed)
    # Repeated programs or aliases do not earn additional rank slots.
    used=set()
    jobs=[]
    unique=set()
    for selector,(b,tag) in designs.items():
        key=tag['logic']
        if key in used:continue
        used.add(key)
        task=bundle.tasks[tag['encoding']]
        for q in questions(task,b,tag,maximum=maximum):
            if len(unique)>=allow and q.id not in unique:continue
            jobs.append((selector,q))
            unique.add(q.id)
    return designs,meta,jobs


def write(w,entries,decisions):
    choices=[]
    first=None
    count=Counter()
    for i,(tag,q) in enumerate(entries):
        z=decisions[q.id]
        count.update(requested=1,solved=bool(z['candidates']))
        for j,answer in enumerate(z['candidates']):
            b=q.bind(answer)
            cost=composition(b,w)
            note=dict(query=q.id,idx=i,rank=j,entry=tag,kind=q.style,fixed=q.hole.fixed,
                  steps=q.hole.steps,answer=answer,estimate=cost,
                  seal=sha(raw([b.cols,b.witness,b.initial,b.enable,b.terminal])))
            count.update(programs=1,changed=b.cols!=q.hole.owner.block.cols,
                        better=cost<composition(q.hole.owner.block,w))
            choices.append((b,note))
            if i==j==0:first=choices[-1]
    result={}
    if first:result['first']=first
    if choices:
        result['best']=min(choices,key=lambda q:q[1]['estimate'])
        result['valid']=choices[0]
    return result,dict(count)
