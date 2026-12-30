"""Cross-check and price broad classical completions of the V3 states.

Only the synthetic fitting prefix is reachable. Previously acquired prices
are reused only for an identical graph, technology, and tool configuration.
New graphs are measured with the same atomic labelling function. The
dataset retains all misses, including cases neither teacher solved.
"""
import expanded
from expanded import (Path,sys,sha,raw,check,cpu,resource,Counter,sqlite3,create,read,commit,tools,
        wide,task,json,freeze,argparse,SimpleNamespace,code as previous)
from proposals import (verify_word,portable,graph,prices,code as origin,checked_source,sample,
         solution,map_all,replay)
from postmap import payload_hash


def code():return sha(Path(__file__).read_bytes()+previous().encode())


def gather(row,a):
    start=cpu()
    pairs=[(task(item['profile'])[1],10) for item in row['rows']]
    answers,stats=wide(pairs,a.width,(0,1))
    t=cpu()
    waiting={}
    groups=[]
    reused={}
    for (p,_),q,options in zip(pairs,row['rows'],answers,strict=True):
        costs=map_all([(len(p.inputs),z) for z in options]) if options else []
        proposals=[]
        seen={sha(raw(y['solution'])) for y in q['kept']}
        for z,c in zip(options,costs,strict=True):
            verify_word(p,z,q['profile'][2])
            w=graph(len(p.inputs),z,4)
            key=sha(w.binary()) if w else None
            if key:
                if key in row['metrics']:reused[key]=row['metrics'][key]
                else:waiting[key]=w
            desc=portable(z)
            proposals.append(dict(solution=desc,charge=replay(p,z,c),graph=key,
                                   duplicate=sha(raw(desc)) in seen))
        groups.append(dict(key=sha(raw(q['profile'][:2])),pool=proposals))
    before=cpu()
    results={**reused,**prices(waiting,a.batch)}
    stats.update(search=t-start,paid=cpu()-before,mapped=len(waiting),cached=len(reused))
    counts=Counter(stats)
    for i,(g,q) in enumerate(zip(groups,row['rows'],strict=True)):
        left=[row['metrics'][m['graphs'][1]][0] if m['graphs'][1] else 0. for m in q['kept']]
        right=[results[m['graph']][0] if m['graph'] else 0. for m in g['pool']]
        counts.update(new=sum(not v['duplicate'] for v in g['pool']),teacher=int(bool(left)),
             added=int(bool(right) and not left),missing=int(not right and not left))
        if left and right:
            counts.update(common=1,cheaper=int(min(left)>min(right)+1.e-6),
                    dearer=int(min(right)>min(left)+1.e-6),saved=min(left)-min(right))
    return dict(i=row['i'],source=payload_hash(row),groups=groups,prices=results,
             cpu=cpu()-start,counts=dict(counts))


def main(a):
    freeze()
    start=cpu()
    src,cfg=checked_source(a.archive)
    d=sqlite3.connect(a.prior.resolve().as_uri()+'?mode=ro',uri=True)
    params=json.loads(d.execute('select stamp from settings where i=0').fetchone()[0])
    check(params['version']==origin() and raw(params['tools'])==raw(tools()) and raw(cfg)==raw(params['source']) and
          params['settings']['widths']==[1,4] and 0<=a.start<a.end<=1024 and not (a.start%8 or a.end%8 or a.step%8) and a.step>0,'lineage')
    setup=dict(code=code(),width=a.width,source=sha(raw(params)),batch=a.batch)
    out=create(a.out,setup)
    total=Counter()
    print('start',sha(raw(setup)),round(cpu()-start,5),flush=True)
    for i in range(a.start,a.end,a.step):
        row=read(d,i)
        check(row is not None and row['i']==i and raw([q['profile'] for q in row['rows']])==
              raw(sample(src,i,params['settings']['take'],params['settings']['seed'])),'questions')
        g=read(out,i)
        if g is None:
            g=gather(row,a)
            commit(out,i,g)
        check(g['source']==payload_hash(row),'replay record')
        total.update(g['counts'])
        print(i,{k:round(v,4) for k,v in total.items()},round(cpu()-start,4),
              resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','prior','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,step=8,end=1024,width=64,batch=48).items():
        p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
