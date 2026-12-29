"""Write a strict projection first and use its hidden gates for completion.

The two visible outputs need to admit *some* third coordinate on every
input. They are never trained against a specific assignment to that wire.
The phase and readout-side bit must be common to all four data rows of
one instruction. After decoding, recover obligations on the last output
from the original relation, without using the compressed task for proof.
"""
from complete_pin import (sha,raw,require,cpu,time,Path,Counter,read,restore,library,semantic,
             variable,scalar,basis,dataclass,composition,Program,space,inspect,pack,reduce_problem,
             code as interpolate,material,fill,table,nibble,op,json,reference,argparse,random,
             resource,parts)
from archive import PATHS
from choose import Bundle,Generator,torch,np,code as learning
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+(interpolate()+learning()).encode())


def responses(word,j):
    u,v=(i for i in range(3) if i!=j)
    response=[]
    for k in range(4):
        x=((k&1)<<u)|((k>>1)<<v)
        response.append((word>>x&1)|((word>>(x|(1<<j))&1)<<1))
    return tuple(response)


# For each eight-bit mask and omitted index, a four-entry table of allowed
# values on the missing bit, including the empty set for impossible pairs.
PERMITS=tuple(tuple(responses(word,j) for word in range(256)) for j in range(3))


@dataclass(frozen=True)
class Demand:
    rel:object
    law:int
    decoder:int
    omitted:int
    phase:tuple
    rows:tuple

    def obligations(self):
        inverse=PERMITS[self.omitted]
        return tuple(sum(int(bool(v))<<i for i,v in enumerate(inverse[x])) for x in self.rows)

    def finish(self,pair,reuse=True):
        x,y=map(lambda t:table(t,self.rel.m),pair)
        on=off=0
        inverse=PERMITS[self.omitted]
        free=0
        for i,q in enumerate(self.rows):
            label=((x>>i)&1)|(((y>>i)&1)<<1)
            v=inverse[q][label]
            require(v!=0,'writer broke the existential constraint')
            if v==1:off|=1<<i
            elif v==2:on|=1<<i
            else:free+=1
        missing,cost=fill(self.rel.m,pair,on,off,reuse)
        trio=list(pair)
        trio.insert(self.omitted,missing)
        cell=inspect(self.rel,self.law,space()[self.decoder],tuple(trio),self.phase)
        shared=(parts(pair[0])|parts(pair[1]))&parts(missing)
        return cell,dict(cost=cost,free=free,reuse=sum(q[0] in ('and','or','mux','xor') for q in shared),
                         rows=len(self.rows),seal=sha(raw([cell.cols,cell.initial,cell.enable,cell.terminal])))


def demands(task,decoder,command):
    y,_,labels=task.run([decoder],[PATHS[command]])
    if int(y[0,0])<0:return
    base=tuple(int(t)&7 for t in y[0,19::2])
    # No constructed leaf formula or prior signal is an input to the model.
    # The backward solve supplies only a consistent state phase and side bit.
    allowed=labels[0]
    wide=tuple(max(range(6),key=lambda j:int(choice[j]).bit_count()) for choice in allowed)
    r=task.rel
    for phase in dict.fromkeys((base,wide)):
        masks=tuple(int(allowed[i,phase[i]]) for i in r.indices)
        rows=tuple((v>>(j*8))&255 for v in masks for j in range(4))
        require(all(rows),'bad commitment')
        for j in (2,0,1):
            yield Demand(r,task.encoding,decoder,j,phase,rows)


def controls(d,s,style):
    rel=d.rel
    m=rel.m
    inverse=[]
    for j in range(4):
        for z in range(4):
            inverse.append(pack((v>>z)&1 for v in s[j::4]))
    a=[pack((d.phase[i]%3)==1 for i in rel.indices),
       pack(d.phase[i]//3 for i in rel.indices)]
    truth=[]
    for j in range(8):
        for part in ('emit','transition'):
            truth.append(pack((getattr(t,part)>>j)&1 for t in rel.values))
    opcodes=list(basis(m)[1])
    cofs=[]
    # Direct Boolean derivatives of the *response sets*, with no observed
    # target signal. Two opcodes are allowed to share a control encoding.
    for i in (1,2):
        for j in range(4):
            cofs.append(pack(bool(((x&-x).bit_length()-1)&i) for x in s[j::4]))
    for j in range(4):
        cofs.append(pack(x&1 for x in s[j::4]))
    if style=='responses':terms=a+cofs+inverse+truth+opcodes
    elif style=='table':terms=truth+a+inverse+opcodes
    elif style=='direct':terms=opcodes+a+truth+inverse
    elif style=='inverse':terms=inverse+cofs+truth+a+opcodes
    else:raise ValueError('unknown ordering')
    full=nibble(m)[0]
    hidden=[variable(0),variable(1),*map(scalar,terms)]
    used={0,full}
    for h in hidden:
        f=table(h,m)
        if f in used:continue
        used.update((f,full^f))
        yield h,f


@dataclass(frozen=True)
class Ask:
    demand:Demand
    atoms:tuple
    task:tuple
    order:str
    origin:int

    @property
    def id(self):return sha(raw(self.task))

    def finish(self,solution,reuse=True):
        return self.demand.finish(material(self.atoms,solution,self.demand.rel.m),reuse)


def compile_queries(bundle,actions,maximum=8,limit=24,styles=('responses','direct','table','inverse')):
    require(1<=limit<=256 and 2<=maximum<=12,'budget')
    proposals=[]
    for i,(k,j,command,score) in enumerate(actions):
        task=bundle.tasks[k]
        proposals.append(list(demands(task,j,command)))
    # Distribute queries across the three coordinates before searching
    # alternative assignments. One solver request can serve many contexts.
    seen=set()
    done=set()
    for name in styles:
        for h in range(6):
            for i,options in enumerate(proposals):
                if h>=len(options):continue
                d=options[h]
                target=d.obligations()
                pool=list(controls(d,target,name))
                pair=reduce_problem(target,pool,maximum)
                if pair is None:continue
                args,problem=pair
                q=Ask(d,args,problem,name,i)
                key=d.law,d.decoder,d.phase,d.omitted,args,problem
                if key in done:continue
                if len(seen)>=limit and q.id not in seen:continue
                seen.add(q.id)
                done.add(key)
                yield q


def entries(questions,decoded,w,reuse=True):
    z=Counter()
    records=[]
    table={}
    for i,q in enumerate(questions):
        d=q.demand
        rec=decoded[q.id]
        z.update(requests=1,solved=bool(rec['candidates']))
        for j,answer in enumerate(rec['candidates']):
            b,recovery=q.finish(answer,reuse)
            signature=recovery['seal']
            if signature in table:continue
            p=composition(b,w)
            note=dict(**recovery,request=q.id,origin=q.origin,law=d.law,decoder=d.decoder,
                      order=q.order,omitted=d.omitted,id=i,rank=j,price=p,steps=len(answer['gates']))
            records.append(note)
            table[signature]=b
            z.update(cells=1,shared=int(note['reuse']>0),linked=note['reuse'])
    return [(table[t['seal']],t) for t in records],dict(z)



def test(a):
    """Use the first allowed pair per compressed row as an independent witness."""
    begin=cpu()
    lib=library()
    bank=read(a.book)
    z=Counter()
    for j in range(a.start,a.end):
        r=bank['parts']['train'][j]
        words=restore(r)
        w=r['width']
        q=Bundle.make(words,w,lib)
        choices=q.proposed('cheap',957,6)
        tasks=list(compile_queries(q,choices,limit=12))
        require(tasks,'missing query')
        for x in tasks[::max(1,len(tasks)//4)]:
            d=x.demand
            xs,ys,mask=x.task
            vectors=[]
            originals=list(zip(*(semantic(t,2,d.rel.m) for t in x.atoms),strict=True))
            region={tuple(t>>i&1 for t in xs):next(k for k,v in enumerate(ys) if v>>i&1)
                 for i in range(mask.bit_length())}
            for row in originals:
                vectors.append([region.get(tuple(t>>i&1 for t in row),0) for i in range(4)])
            full=basis(d.rel.m)[0]
            pair=[]
            for h in range(2):
                terms=[scalar(pack(v[i]>>h&1 for v in vectors)) for i in range(4)]
                for k in range(2):
                    terms=[op('mux',full,variable(k),u,v) for u,v in zip(terms[::2],terms[1::2],strict=True)]
                pair.append(terms[0])
            b,c=d.finish(pair)
            u,y=reference(words,w)
            require(u.load(b.graph(w,'bk'))==y,'invalid full circuit')
            z.update(circuits=1,lanes=w,compressed=mask.bit_length(),rows=len(d.rows),reused=int(c['reuse']>0))
        z.update(parents=1,questions=len(tasks))
        print(j,dict(z),round(cpu()-begin,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    for k,v in dict(start=1472,end=1488).items():p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())

