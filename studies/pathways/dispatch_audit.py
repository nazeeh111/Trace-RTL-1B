"""Development-only tests on processor families exposed before this study."""
from dispatch_query import (json,raw,cpu,require,resource,torch,Path,sys,sha,argparse,asdict,
            requests,domain,Counter,Problem,Solution,Ask,Law)
from dispatch_cell import (Site,probes,Assembly,combine,attach,direction,tree_of,
                   methods,reference,rtl,measure)
from adaptive_smoke import exposed
from adaptive_digits import DigitPlan
from signed_rows import verify_all
from whole_word import read
from dataclasses import replace
import time,gzip


def build(site,cell,tree='early',movement='binary',position=1):
    t=tree_of(site.w,tree)
    if not site.d:return attach(site,cell,t)
    d=site.d
    core=cell.graph(site.w,t)
    cuts=probes(core,d)
    a=Assembly(d,core,cuts,'coupled',sha(core.binary()),False)
    if movement in ('binary','head','pairs','middle'):net=direction(d.k,movement)
    elif movement=='retain':
        net=direction(d.k,'head')
        net=DigitPlan(net.masks,net.debits,decode=2)
    else:net=dict(methods(d.k))[movement]
    order=(min(position,len(cuts)-1),)*net.depth()
    return combine(site.rec,a,net,order)[0] if site.rec else a.graph(net,order)


def identity():
    return sha(b''.join((Path(__file__).parent/k).read_bytes() for k in
           ('dispatch_cell.py','dispatch_query.py','dispatch_audit.py')))


def run(a):
    torch.set_num_threads(1)
    start=cpu()
    folder=a.out
    folder.mkdir(exist_ok=True)
    for num in a.which:
        key=f'chip{num:02}_1'
        try:site,info=exposed(key,a.root/'blind143')
        except StopIteration:
            print('abstain',key,'incomplete word',flush=True)
            continue
        for category in a.kind:
            tick=cpu()
            allq=requests(site.values,a.budget,category)
            file=folder/(key+'.'+category+'.ask.json')
            problem=[q.signature for q in allq]
            job=dict(id=key,kind=category,budget=a.budget,engine=identity(),info=info,items=problem)
            packet=raw(job)
            if file.exists():
                original=file.read_bytes()
                saved=json.loads(original)
                require(raw(dict(saved,engine=identity()))==packet,'request changed')
                packet=original
            else:file.write_bytes(packet)
            print(key,category,Counter(len(p[0]) for p in problem),
                    sum(not q.relation.cartesian() for q in allq),round(cpu()-tick,3),flush=True)
            if not a.stem:continue
            result=folder/(file.name.replace('ask.json',a.stem+'.json.gz'))
            evals=json.loads(gzip.decompress(result.read_bytes()))
            require(evals['ask']==sha(packet),'wrong source')
            for mode,record in evals['models'].items():
                choices={}
                seen=set()
                failures=Counter()
                counts=Counter()
                for i,(q,group,steps) in enumerate(zip(allq,record['solutions'],record['roster'],strict=True)):
                    for k,(gates,roots) in enumerate(group):
                        sol=Solution(tuple(map(tuple,gates)),tuple(roots))
                        key_=(q.law,len(q.words),q.flips,sol)
                        if key_ in seen:continue
                        seen.add(key_)
                        counts['answers']+=1
                        cell,missing=q.instantiate(site.values,sol)
                        if missing:
                            failures[len(missing)]+=1
                            continue
                        counts['full']+=1
                        kind='forced' if k>=steps['initial'] else 'initial'
                        counts[kind]+=1
                        cost=sol.charge()
                        unique=(q.law,cell.program,cell.codes)
                        if unique not in choices:choices[unique]=(cell,(i,k),cost,kind)
                print(key,category,mode,'cells',dict(counts),len(choices),dict(failures),
                      round(cpu()-tick,3),flush=True)
                graphs={}
                per={}
                shortlist=sorted(choices.values(),key=lambda z:(z[2],z[1]))[:a.take]
                for cell,(i,k),cost,origin in shortlist:
                    graph=build(site,cell)
                    h=sha(graph.binary())
                    graphs[h]=graph
                    per[h]=dict(i=i,k=k,cost=cost,origin=origin,score=graph.score())
                if graphs:
                    proof=[verify_all(site,g,bool(site.taps)) for g in graphs.values()]
                    require(len(proof)==len(graphs),'incomplete check')
                    print(key,category,mode,'proved',len(proof),sorted((p['score'],p['origin'])
                       for p in per.values())[:3],round(cpu()-tick,3),flush=True)
    print('cost',round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out'):p.add_argument(k,type=Path)
    p.add_argument('--which',type=int,nargs='+',default=[4,11,12,13,15,29])
    p.add_argument('--kind',nargs='+',default=['all','open'])
    p.add_argument('--budget',type=int,default=48)
    p.add_argument('--take',type=int,default=8)
    p.add_argument('--stem')
    run(p.parse_args())

