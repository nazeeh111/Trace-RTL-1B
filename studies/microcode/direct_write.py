"""Ask the sparse model for complete constructions, without a seed graph.

Configurations are derived from terminal semantics. Compare the exact same
sets of scalar inputs with a fixed-policy writer and an expert ablation.
Classical completions are measured separately and are never handed to the
generator. A training record contains every emitted answer and failure.
"""
from birth import (openings,read,restore,Relation,Counter,resource,argparse,Path,
                time,cpu,sha,raw,arm,require,random,code as grammar)
from fast_two_wire import client
from lab import (torch,library,Task,reference,static,base,cells,program,generate,
                db_open,zlib,fetch,json,stamp,outcome)
from contextlib import ExitStack


def code():return sha(Path(__file__).read_bytes()+grammar().encode())


def request(rel,a):
    offers=list(openings(rel,a.budget,a.inputs,a.encoding))
    return offers,{p.id:p.task for p in offers}


def trial(row,lib,a):
    values=restore(row)
    style=arm(row) if a.style=='shuffle' else a.style
    rel=Relation(values,style)
    offers,questions=request(rel,a)
    return rel,offers,questions


def write(offers,decode):
    result={}
    choices={}
    for i,p in enumerate(offers):
        v=decode[p.id]
        for j,program_ in enumerate(v['candidates']):
            b=p.bind(program_)
            tag=str(i)+'.'+str(j)
            result[tag]=b
            choices[tag]=dict(query=p.id,offer=j,connector=list(vars(p.form).values()),style=p.encoding,
                   assignment=sha(raw([p.assign,p.colors])),seal=sha(raw([b.cols,b.witness])),
                   latent=len(p.signals)-2,states=len(p.colors),steps=len(program_['gates']))
    return result,choices


def render(r,lib,rel,offers,decoded,a):
    width=r['width']
    candidates,labels=write(offers,decoded)
    # Use all candidates written by the model, not any fixed answer,
    # for the learned choice and for coverage and hitting rates.
    task=Task(rel,lib)
    selection,_=generate(task,width,'catalogue',None,None)
    cmp_={'classic':static(rel,lib)[1],'root':program(task,width,())[1],'priced':selection[0][1]}
    labels.update({k:{} for k in cmp_})
    tree=base(width-1,'bk')
    policy=cells(tree,'mux',random.Random(270))
    u,y=reference(restore(r),width)
    graphs={}
    for label,b in {**candidates,**cmp_}.items():
        g=b.graph(width,tree,policy)
        h=sha(g.binary())
        if h not in graphs:
            require(u.load(g)==y,'functional mismatch')
            graphs[h]=g
        labels[label].update(score=g.score(),graph=h)
    preferred=min(candidates,key=lambda k:labels[k]['score'],default=None)
    first=next(iter(candidates),None)
    interested={labels[k]['graph'] for k in [*cmp_,preferred,first] if k is not None}
    return dict(choices=labels,first=first,best=preferred,attempts=len(candidates),nodes=len(u.nodes),
                implementations=len(graphs),questions=len(offers),style=rel.style),{h:graphs[h] for h in interested}


def stats(rec,bins):
    for r in rec['results']:
        bins['parents']+=1
        bins['attempts']+=r['attempts']
        if r['best'] is None:continue
        bins['covered']+=1
        values=r['choices']
        a=values[r['best']]['score'][0]
        f=values[r['first']]['score'][0]
        bins['first']+=100*(1.-f/values['classic']['score'][0])
        for label in ('classic','root','priced'):
            other=values[label]['score'][0]
            bins[label]+=100*(1.-a/other)
            bins[label+'.hits']+=int(a<other)
    d=rec['decoder']
    bins.update(questions=len(d['out']),solved=d['stats'].get('solved',0),decode=d['cpu'],
                visits=sum(d.get('experts',{}).values()),cpu=d['cpu']+rec['cpu'])


def run(a):
    torch.set_num_threads(1)
    book=read(a.parents)
    lib=library()
    with client(a.writer,a.beam,a.limit,a.extra,a.cache) as (hello,solve):
        opts={k:v for k,v in vars(a).items() if k not in ('parents','out','start','end')}
        config=dict(engine=code(),book=sha(raw(book)),settings=opts,policy=hello['cfg'],
                    technology=stamp() if a.map else None)
        print(sha(raw(config)),round(hello['setup'],3),flush=True)
        db=db_open(a.out,config)
        bins=Counter()
        require(a.start%a.chunk==a.end%a.chunk==0,'chunk alignment')
        for n in range(a.start,a.end,a.chunk):
            rows=book['parts']['train'][n:n+a.chunk]
            require(len(rows)==a.chunk,'missing inputs')
            key=sha(raw([x['digest'] for x in rows])),'train',n
            rec=fetch(db,key)
            if not rec:
                t=cpu()
                wall=time.monotonic()
                jobs=[]
                table={}
                for row in rows:
                    rel,offers,tasks=trial(row,lib,a)
                    jobs.append((row,rel,offers))
                    table.update(tasks)
                answer=solve(table)
                results=[]
                pool={}
                for row,rel,offers in jobs:
                    details,graphs=render(row,lib,rel,offers,answer['out'],a)
                    results.append(dict(details,parent=row['digest']))
                    pool.update(graphs)
                measured=outcome(pool) if a.map else {}
                rec=dict(results=results,decoder=answer,measurement=measured,
                    cpu=cpu()-t,wall=time.monotonic()-wall)
                with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(rec),5)))
            stats(rec,bins)
            if n-a.start<3*a.chunk or (n//a.chunk)%8==7:
                print(n,{k:round(v,2) for k,v in bins.items()},flush=True)
        print('total',dict(bins),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parents','out'):p.add_argument(k,type=Path)
    p.add_argument('writer')
    p.add_argument('--style',default='steady',choices=['shuffle','free','blank','steady'])
    p.add_argument('--encoding',nargs='+',default=['cofactor','polynomial','binary'])
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=3,limit=9,extra=0,cache=160,budget=6,inputs=8,start=0,end=128,chunk=4).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
