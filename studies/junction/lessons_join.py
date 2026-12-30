"""Gather transfer consequences for jointly generated ALU programs.

Take *only* the pre-existing training partition. Add mixed movement
instructions without deleting a single unique arithmetic operation.
Construct every action list before requesting measurements. Pay for
all unique proposals. Store even terminal failures and all controls.
"""
from operators import (sha,raw,cpu,time,Path,json,resource,Counter,argparse,random,gen,
    local,bind,boot,gates,restore,read,torch,np,digest,require,oracle,certify,build,Author,
    Policy,Moves,decode,fixed,encode,count,asdict,outcome,stamp,check)
from wordcraft import beam
from functools import lru_cache
import zlib,sqlite3,os
from collections import defaultdict

ROOT=Path(__file__).resolve().parent
VERSION=1
FOLD='pass'
MODES=('reverse','separate','carry','inject','pass')


def code():
    return sha(raw([VERSION,beam.code(),*(digest(ROOT/f) for f in
          ['operators.py','intersections.py','lessons_join.py','../foundry/wordcraft.py'])]))


def dataset(book,start,n):
    """Fixed development family, deterministic subsample independent of scores."""
    rows=book['parts']['train']
    require(len(rows)>=start+n and start>=256 and n>=1,'invalid training scope')
    seen={v['tag'] for k,group in book['parts'].items() if k!='train' for v in group}
    selected=[]
    kept=set()
    for i,row in enumerate(rows):
        if i<start or row['width'] not in (16,32):continue
        require(row['tag'] not in seen and row['tag'] not in kept,'identity collision')
        selected.append(i)
        kept.add(row['tag'])
        if len(selected)==n:break
    require(len(selected)==n,'insufficient training data')
    return selected


def variation(row):
    w=row['width']
    base=restore(row)
    rng=random.Random('cells.word.junction.1.'+row['digest'])
    q=rng.choice(((1,2,3),(1,2,3),(1,2,3),(1,2),(1,3),(2,3)))
    width=rng.random()<.18
    data=list(base)
    op=[0]*len(data)
    low=[False]*len(data)
    free=[]
    for val in dict.fromkeys(base):
        where=[i for i,k in enumerate(base) if k==val]
        rng.shuffle(where)
        free.extend(where[1:])
    if len(free)<len(q):
        free.extend(range(len(base),len(base)*2))
        data.extend(base)
        op.extend(op)
        low.extend(low)
    rng.shuffle(free)
    directions=list(q)+[rng.choice(q) for _ in range(rng.randrange(0,min(len(free)-len(q),3)+1))]
    cells=sorted(free[:len(directions)])
    for j,c in zip(cells,directions,strict=True):
        op[j]=-c if width else c
        data[j]=local(0)
    require(set(base)<={x for i,x in enumerate(data) if not op[i]},'lost instruction')
    return tuple(data),Moves.make(w,tuple(op),tuple(low))


def union(values,moves):
    ops=tuple(dict.fromkeys(values+(local(0),local(10),local(15))))
    return ops+(ops[0],)*((1<<(len(ops)-1).bit_length())-len(ops))


def alternatives(engine,values,moves,w):
    z=union(values,moves)
    rows,trace=engine.decode(z,w,True)
    return [key for key,*_ in rows],{k:trace.get(k,0) for k in ['network','actions','states']}


def schedule(w,rng,many):
    k=w.bit_length()-1
    neutral=k//2
    # Dense uniform sweep to measure how expressive the new language
    # needs to be. Include both neighbors of the central split.
    seq=[(t,fixed(w,neutral)) for t in MODES]
    for t in range(k+1):
        if t!=neutral:seq.append(('carry',fixed(w,t)))
    for i in range(many):
        # A synthetic subtree decision, independent of the measures.
        # Adjacent decisions are matched by one changed subtree.
        level=rng.randrange(1,min(k,3)+1)
        start=1<<level
        d=list(fixed(start,rng.randrange(max(0,neutral-1),min(k-level,neutral+1)+1)))
        pos=rng.randrange(len(d))
        x=rng.randrange(k-level+1)
        if x==d[pos]:x=(x+1)%(k-level+1)
        d[pos]=x
        seq.append(('carry',tuple(d)*(w//len(d))))
    return list(dict.fromkeys(seq))


class Circuit:
    def __init__(self,values,moves,w,key,style,offset=0):
        self.bound={}
        self.values=values
        self.moves=moves
        self.width=w
        self.key=key
        self.style=style
        self.offset=offset

    def emit(self,mode,cuts):
        need=self.moves.demands(self.values,mode)
        if need not in self.bound:
            inst,pins=bind(need,self.key)
            self.bound[need]=gates(inst,self.style,self.width,self.offset)
        b,t=self.bound[need]
        return build(self.values,self.moves,b,t,self.width,cuts,mode)


def draw(row,policy,computed,n):
    t=cpu()
    w=row['width']
    ops,moves=variation(row)
    rng=random.Random('cells.word.dag.1.'+row['digest'])
    i=0 if rng.random()<.5 else rng.randrange(4)
    keys,tally=alternatives(policy,ops,moves,w)
    used=policy.identity
    alternate=False
    if not keys:
        alternate=True
        used=computed.identity
        keys,tally=alternatives(computed,ops,moves,w)
    key=keys[min(i,len(keys)-1)]
    style=rng.choice(('2','2','bk','3'))
    processor=Circuit(ops,moves,w,key,style)
    graphs={}
    entries=[]
    for mode,cut in schedule(w,rng,n):
        g=processor.emit(mode,cut)
        h=sha(g.binary())
        graphs[h]=g
        entries.append(dict(mode=mode,position=encode(cut),graph=h,shape=g.score()))
    made=cpu()
    ref=oracle(ops,moves,w)
    for g in graphs.values():certify(ref,g)
    proven=cpu()
    z=outcome(graphs)
    return dict(row=row['digest'],family=row['family'],width=w,token=key.hex(),layout=style,
        moves=asdict(moves),entries=entries,prices=z,source=used,alternate=alternate,
        inference=tally,states=len(ref[0].dep),prove=proven-made,generate=made-t,
        map=cpu()-proven,cpu=cpu()-t)


def database(path,cfg):
    d=sqlite3.connect(path,timeout=120)
    d.executescript('''pragma journal_mode=wal;
    create table if not exists header(id int primary key, config blob);
    create table if not exists parents(id int primary key, token text unique, item blob);
    ''')
    with d:d.execute('insert or ignore into header values(0,?)',(raw(cfg),))
    require(d.execute('select config from header where id=0').fetchone()[0]==raw(cfg),'changed cohort')
    return d


def run(a):
    boot()
    start=cpu()
    book=read(a.book)
    ids=dataset(book,a.first,a.n)
    require(0<=a.shard<a.workers<=len(ids),'work allocation')
    teacher=Author(a.library,Policy(source='library',limit=4))
    policy=Author(a.model,Policy(width=64,limit=4))
    cfg=dict(ver=code(),book=sha(raw(book)),ids=ids,split='train',development=FOLD,plans=a.plans,
      algorithm=policy.identity,teacher=teacher.identity,platform=stamp())
    d=database(a.db,cfg)
    stats=Counter()
    print('setup',sha(raw(cfg)),cpu()-start,flush=True)
    for i in ids[a.shard::a.workers]:
        src=book['parts']['train'][i]
        old=d.execute('select item from parents where id=?',(i,)).fetchone()
        if old:
            item=json.loads(zlib.decompress(old[0]))
            require(item['row']==src['digest'],'invalid row')
        else:
            item=draw(src,policy,teacher,a.plans)
            with d:d.execute('insert into parents values (?,?,?)',(i,src['digest'],zlib.compress(raw(item))))
        stats.update(rows=1,graphs=len(item['prices']),entries=len(item['entries']),
              alternate=int(item['alternate']),bad=sum('error' in p for p in item['prices'].values()),
              cpu=round(item['cpu'],4),map=round(item['map'],4),prove=round(item['prove'],4))
        print(i,dict(stats),resource.getrusage(0).ru_maxrss,flush=True)
    print('finished',dict(stats),cpu()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('book','model','library','db'):p.add_argument(name,type=Path)
    for k,v in dict(n=240,first=400,plans=4,workers=1,shard=0).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
