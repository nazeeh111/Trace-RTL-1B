"""Bounded whole-word submissions, shared between development and the local tool.

Each method nominates up to three proposals before physical measurements.
A private cost trace is reduced to hashes and non-source structural facts.
"""
from whole_word import (Site,Brain,solver,forge,Path,sys,HERE,ROOT,sha,raw,tag,cpu,settings,copy,
    argparse,torch,library,require,verify,rtl,cec,sources,processor,Counter,measure,
    json,resource,write,time,code as inference)
from itertools import groupby


def code():return sha(Path(__file__).read_bytes()+inference().encode())


def options():
    p=argparse.ArgumentParser(add_help=False)
    settings(p)
    return p.parse_args([])


def safe_verify(subject,g):
    try:return verify(subject,g)
    except ValueError as e:
        # The sole recovery case is exhaustion of the internal diagram.
        if str(e)!='decision node cap':raise
    h=sha(g.binary())
    require(cec(subject.g,{h:g})[h]['checked']=='proved','indeterminate proof')
    return dict(cec=h,reference=sha(subject.g.binary()))


def compact(meta,plan,desc):
    """Never include the instruction table or a truth mask in a receipt."""
    record=meta['cells']
    programs=record['members']
    trace={}
    for name,s in programs.items():
        k,d=s
        trace[name]=dict(generator=d['generator'],seal=k)
        if d['generator'] not in ('conventional','seed'):
            trace[name].update(solution=d['solution'],gates=d['steps'],reuse=d['reuse'],
                               rank=d['rank'],request=d['request'])
    stats=dict(width=desc.w,functions=len(set(desc.values)),modes=len(desc.values),
            taps=int(bool(desc.taps)),mobile=int(bool(desc.d)),
            screened=meta['screened'],queries=meta['queries'],planning=meta['probes'],
            factors=meta['steps'],motion=meta['planes'],hypotheses=record.get('hypotheses',0),
            requests=record.get('requests',0),expanded=record.get('visits',0),experts=record.get('experts',0))
    path=[(n,len(list(a))) for n,a in groupby(plan['cells'])]
    choice=dict(members=trace,shape=path,carry=plan['carry'],schedule=plan['wire'],seal=plan['seal'],
                forecast=plan['pred'],objectives=plan['criteria'],matrix=meta['matrix'],
                origin=plan['origin']['kind'],solver=record.get('reply'),order=meta['selected'])
    return stats,choice


def propose(rec,taps,proof,a,lib,brain,authorize=None):
    t=cpu()
    site=Site.recovered(rec,taps)
    s=rec.subject
    with solver(a) as (hello,solve):
        if authorize:authorize(hello)
        items,meta=forge(site,lib,brain,solve,a)
    start=cpu()
    rows=[]
    for g,v in items:
        stats,choice=compact(meta,v,site)
        trace=dict(program=v['seal'],candidate=v['graph'],graph=v['score'],
             stats=stats,choices=choice,seed_graphs=[s.g.score()])
        stats.update(normalizations=proof.get('rewrites',0))
        try:
            stats['proof']=safe_verify(s,g)
            text=rtl(s,g)
        except (ValueError,ArithmeticError,RecursionError):
            trace['error']='unproved graph'
            text=None
        rows.append((text,trace))
    first=cpu()
    for _,r in rows:
        r['stats'].update(peak=resource.getrusage(0).ru_maxrss,
                         batch=first-t,internal_proof=first-start)
    return rows


def trial(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    brain=Brain.build(a)
    a.out.mkdir(exist_ok=True,parents=True)
    data=copy(a)
    data.inputs=a.dataset
    for name,src in sources(data):
        start=cpu()
        rec,taps,proof=processor(src)
        rows=propose(rec,taps,proof,a,lib,brain)
        v=dict(engine=code(),source=sha(src),predictors=brain.stamp,
          writer=a.writer,ranker=a.source,head=a.head,generation=cpu()-start,
          traces=[r for _,r in rows],metrics={})
        path=a.out/(name+'.json')
        if path.exists():
            old=json.loads(path.read_bytes())
            for k in ['engine','source','predictors','writer','ranker','head']:
                require(old[k]==v[k],'stale trial')
            require([t['candidate'] for t in v['traces']]==[t['candidate'] for t in old['traces']],
                'new candidates')
            v['metrics']=old['metrics']
        write(path,v)
        for i,(text,r) in enumerate(rows,1):
            q=r['choices']
            print(name,i,r['candidate'][:10],r['graph'],q['shape'],q['schedule'].get('path'),
                  q['forecast'][:3],round(v['generation'],2),r.get('error',''),flush=True)
        for text,r in rows:
            if text is None or not a.map:continue
            h=r['candidate']
            if h not in v['metrics']:
                v['metrics'][h]=measure(text,rec.subject.top)
                write(path,v)
            z=v['metrics'][h]
            print(h[:10],z.get('area'),z.get('slack'),flush=True)
        v['cpu']=cpu()-start
        write(path,v)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument('dataset',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--map',action='store_true')
    trial(p.parse_args())
