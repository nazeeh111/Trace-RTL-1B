"""Direct two-output word generation, including literal synthesis and audits."""
from recurrence import (requests,read,restore,cpu,time,raw,sha,require,library,GATES,Path,argparse,json,
           Counter,Problem,reference,op,scalar,variable,flip,pack,basis,composition,resource,code as generator)
from reverse import db_open,fetch,zlib,stamp,outcome
from foldout import baselines,validate,arm,code as measures
from dataclasses import replace
import sys,random,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'liveness'))
from compare import client
from contextlib import contextmanager


def code():return sha(Path(__file__).read_bytes()+(generator()+measures()).encode())


def table(v,m):
    high=basis(m)[0]
    terms=[scalar(pack((x>>i)&1 for x in v)) for i in range(8)]
    for j in range(3):
        terms=[op('mux',high,variable(j),a,b) for a,b in zip(terms[::2],terms[1::2],strict=True)]
    return terms[0]


def test(a,bank,lib):
    start=cpu()
    counts=Counter()
    rng=random.Random(9281)
    for idx in range(a.start,a.end):
        row=bank['parts']['train'][idx]
        w=row['width']
        words=restore(row)
        y=list(requests(words,lib,w,a.inputs))
        pool={}
        counts.update(n=1,queries=len(y),distinct=len(set(q.id for q in y)))
        for q in rng.sample(y,min(len(y),3)):
            t=q.problem
            f=[]
            out=[]
            for r,hot in zip(t.rules,t.gate,strict=True):
                emit=r.emit if hot else rng.randrange(256)
                carry=r.transition
                if not carry:
                    carry=rng.randrange(256)
                    if t.invariant==0:carry&=240
                    elif t.invariant==1:carry|=240
                f.append(carry)
                out.append(emit)
            cell=t.check((table(f,t.m),table(out,t.m)))
            for style in ['direct','cofactors']+(['high','low'] if cell.monotone else []):
                g=replace(cell,style=style).graph(w,'bk')
                pool[sha(g.binary())]=g
            for style in ('high','low'):
                adjusted=list(f)
                for i,r in enumerate(t.rules):
                    if not r.transition:adjusted[i]=255 if t.invariant==1 else 0
                coupled=t.check((table(adjusted,t.m),table(out,t.m)),style)
                g=coupled.graph(w,'sk')
                pool[sha(g.binary())]=g
            # Every restricted row must remain valid under all alias
            # collisions, and the resulting problem must support all samples.
            xs,ys,m=q.task
            require(len(q.signals)==len(xs) and all(any((v>>j)&1 for v in ys)
                     for j in range(m.bit_length())),'compressed targets')
        counts.update(graphs=len(pool),max_nodes=validate(words,w,pool))
        print(idx,w,dict(counts),round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)
    require(counts['graphs']>=2*counts['n'],'insufficient coverage')


@contextmanager
def start(a):
    if a.writer in ('off','parent','current','permuted'):
        with client(a) as ready:yield ready
        return
    from fast_two_wire import client as prior
    with prior(a.writer,beam=a.beam,limit=a.limit,extra=a.extra,cache=a.cache) as ready:yield ready


def decode(solutions,entries,w):
    z=Counter()
    z.update(questions=len(entries),unique=len(solutions))
    chosen=[]
    for j,q in enumerate(entries):
        ans=solutions[q.id]
        if not ans['candidates']:continue
        z['solved']+=1
        for rank,sol in enumerate(ans['candidates']):
            b=q.materialize(sol)
            z.update(cells=1,gates=len(sol['gates']),monotone=b.monotone)
            for style in ['direct','cofactors']+(['high','low'] if b.monotone else []):
                cell=replace(b,style=style)
                h=composition(cell,w)
                seal=sha(raw([cell.next,cell.data,cell.gate,cell.terminal,cell.initial]))
                detail=dict(question=q.id,input=q.signals,context=q.context,idx=j,rank=rank,
                     answer=sol,style=style,price=h,terms=seal)
                chosen.append((cell,detail))
    result={}
    for b,note in chosen:
        if note['idx']==0 and not note['rank']:
            result['first']=(b,note)
            break
    if chosen:
        result['earliest']=chosen[0]
        result['least']=min(chosen,key=lambda p:p[1]['price'])
        result['direct']=min((p for p in chosen if p[0].style=='direct'),key=lambda p:p[1]['price'])
    return result,z


def trial(r,lib,solve,a):
    t=cpu()
    wall=time.monotonic()
    w=r['width']
    words=restore(r)
    pool={}
    actions={}
    def append(k,b,note):
        g=b.graph(w,'bk')
        h=sha(g.binary())
        pool[h]=g
        actions[k]=dict(note,graph=h,score=g.score())
    entries=list(requests(words,lib,w,a.inputs,a.orders))[:a.maximum]
    if entries:
        answers=solve({q.id:q.task for q in entries})
        chosen,stat=decode(answers['out'],entries,w)
        stat.update(inference=answers['cpu'],expansions=sum(t['expanded'] for t in answers['out'].values()))
        for k,(b,note) in chosen.items():append(k,b,note)
    else:stat=Counter()
    build=cpu()-t
    for k,b in baselines(words,w,arm(r),lib):append(k,b,{})
    start=cpu()
    nodes=validate(words,w,pool)
    proof=cpu()-start
    m=outcome(pool) if a.map else {}
    return dict(parent=r['digest'],stats=dict(stat),actions=actions,seal=sha(raw(actions)),
            metrics=m,cpu=cpu()-t+stat['inference'],wall=time.monotonic()-wall,internal=build,
            proof=proof,nodes=nodes)


def stats(v,z):
    a=v['actions']
    require(v['seal']==sha(raw(a)),'witness')
    z.update(v['stats'])
    z.update(n=1,finished='least' in a,direct='first' in a,cpu=v['cpu'],proof=v['proof'])
    def fee(x):
        if not v['metrics']:return x['score'][0]
        m=v['metrics'][x['graph']]
        if m.get('slack',-1)>=0:return m['area']
    prior=[fee(x) for k,x in a.items() if k in ('flat0','flat2','catalogue','static')]
    if not prior or not all(prior):return
    best=min(prior)
    z['eligible']+=1
    for tag in ('least','earliest','first'):
        if tag not in a:continue
        price=fee(a[tag])
        if not price:continue
        z.update({tag+'.wins':price<best,tag+'.area':100*(1-price/best),
                  tag+'.eligible':1,tag+'.gain':100*max(0.,1-price/best)})


def run(a):
    require(0<=a.limit<=10 and 2<=a.inputs<=12 and 0<a.maximum<=512,"request limits")
    bank=read(a.book)
    lib=library()
    if a.writer=='test':
        test(a,bank,lib)
        return
    with start(a) as (greeting,solve):
        cfg=dict(engine=code(),bank=sha(raw(bank)),policy=greeting['cfg'],writer=a.writer,
            technology=stamp() if a.map else None,inputs=a.inputs,orders=a.orders,maximum=a.maximum)
        print(sha(raw(cfg)),greeting.get('setup'),flush=True)
        db=db_open(a.out,cfg)
        z=Counter()
        for i in range(a.start,a.end):
            r=bank['parts'][a.part][i]
            key=r['digest'],a.part,i
            v=fetch(db,key)
            if not v:
                v=trial(r,lib,solve,a)
                with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
            require(v['parent']==key[0],'case')
            stats(v,z)
            if z['n']<=3 or z['n']%8==0:
                gc.collect()
                print(i,{k:round(y,3) for k,y in z.items()},resource.getrusage(0).ru_maxrss,flush=True)
        print('summary',dict(z),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('writer')
    p.add_argument('--file',type=Path)
    p.add_argument('--shards',type=Path)
    p.add_argument('--precision',default='int8')
    p.add_argument('--part',default='train')
    p.add_argument('--map',action='store_true')
    for k,v in dict(start=2040,end=2056,inputs=9,orders=1,maximum=32,beam=2,
                     limit=10,extra=0,cache=64).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
