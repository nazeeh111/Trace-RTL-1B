"""Remap every validation record breaker after an explicit post-selection.

These observations test whether a novel construction also beats its
specific teacher after synthesis. They are conditional diagnostics. The
entire validation population remains the denominator in the policy test.
"""
from transport import (Path,sha,check,file_sha,simulate,construct,torch,restore,
                       observe,block,assign,raw,np)
from tablegen import read,write,restore as source
from routing import uniform,verify,emit
from oracle import DP,trace
from collect_bus import measured,fetch,cpu
from swap_search import settings
from feedback import database
from swap_eval import compare
from alternatives import summary
import argparse
import time


def solve(t,j,row,net,expected):
    m=len(t.data)//2
    context=observe(t.data)
    tensor=block(t,context,j)
    with torch.no_grad():
        p=assign(net(torch.from_numpy(tensor[None]))[0].numpy()).tolist()
    check(p==expected,'changed predictions')
    entries=row['records']
    winner=entries[row['index']]
    record=simulate(t,j,[p])[0]
    check(record[4]<winner['costs'][4] and all(e['perm']!=p for e in entries),'not novel')
    proposals={}
    plans={}
    for label,perm in [('direct',list(range(m))),('network',p),('teacher',winner['perm'])]:
        g,details=construct(t,j,perm,False,uniform(t.selectors-1))
        proposals[label]=g
        plans[label]=details
    proposals['axial']=verify(t,emit(t,DP(t.data).best[1]))
    proposals['affine']=verify(t,emit(t,min(trace(t.data)[0])[1]))
    data={}
    # Each arm gets a single, independently mapped graph.
    results=measured(list(proposals.values()))
    for (key,g),triple in zip(proposals.items(),results,strict=True):
        h=sha(g.binary())
        if key in plans:check(h==plans[key]['graph'],'wrong plan')
        area,slack,mapped=triple
        check(0<area and -100<slack<=2 and len(mapped)==64,'implementation')
        data[key]=dict(graph=h,measured=triple,profile=summary(g))
    check(data['teacher']['graph']==row['graph'],'different teacher')
    return dict(observations=data,plans=plans)


def run(a):
    torch.set_num_threads(1)
    book=read(a.book)
    report=read(a.folder/'report.json')
    trials=read(a.folder/'validation.json.gz')
    file=a.folder/'int8.safetensors'
    net,meta=restore(file)
    check(trials['sha']==file_sha(file)==report['int8'] and report['spec']==meta['training']['spec'],'policy')
    conf=report['spec']['ledger']
    check(settings(book,conf['seed'],conf['count'])==conf,'teacher config')
    db=database(a.db,conf)
    records={r['hash']:r for r in book['parts']['selection']}
    events=[]
    seen=set()
    tick=cpu()
    start=time.monotonic()
    for code,pivot,perm,cost,base,fixed,teacher,novel in trials['records']:
        check((code,pivot) not in seen,'repeated decision')
        seen.add((code,pivot))
        if cost[4]>=teacher:continue
        check(novel,'expected new permutation')
        rec=records[code]
        case=fetch(db,rec)
        t=source(rec)
        q=case['search'][pivot]
        check(q['records'][q['index']]['costs'][4]==teacher and
              simulate(t,pivot,[perm])[0].tolist()==cost,'changed cost')
        result=solve(t,pivot,q,net,perm)
        events.append(dict(case=rec,pivot=pivot,score=cost[4],baseline=teacher,**result))
        areas={k:r['measured'][:2] for k,r in result['observations'].items()}
        print(rec['family'],rec['index'],pivot,areas,round(cpu()-tick,3),flush=True)
    check(len(seen)==report['quantized']['cases'] and len(events)==report['quantized']['record'],'coverage')
    write(a.out,dict(population=len(seen),records=events,model=trials['sha'],cpu=cpu()-tick,
                     wall=time.monotonic()-start,gpu_seconds=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','folder','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
