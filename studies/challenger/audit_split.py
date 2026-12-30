"""Verify the experiment's internal synthetic split and summarize inference cost.

The training bank provides both exact source IDs and the generator's own
semantic-profile tags. We check overlap in both key spaces and measured AIG
identity. The conditional transfer and CPU checks are optional. No path to
a prospective design or an independent holdout is used in this audit.
"""
from bundle import Path,require,canonical,sha,feed,json,argparse
from collections import Counter
from itertools import combinations
from statistics import median


def populations(bank):
    require(len(bank)==4096 and len({x['tag'] for x in bank})==4096,'training tags')
    eligible=[i for i,row in enumerate(bank[:3200]) if row['family'] in ('arith','logic','compare')]
    train=[i for i in eligible if int(bank[i]['digest'][:10],16)%7]
    dev=[i for i in eligible if not int(bank[i]['digest'][:10],16)%7]
    groups=('borrow','pass','bitclear')
    test=[i for i in range(3900,4096) if bank[i]['family'] in groups]
    follow=sorted(j for f in groups for _,j in sorted((bank[i]['digest'],i)
                  for i in range(2900,3200) if bank[i]['family']==f)[:16])
    state=sorted(j for f in groups for _,j in sorted((bank[i]['digest'],i)
                  for i in range(2600,2900) if bank[i]['family']==f)[:8])
    hybrid=sorted(j for f in groups for _,j in sorted((bank[i]['digest'],i)
                  for i in range(2300,2600) if bank[i]['family']==f)[:8])
    return dict(train=train[:160],dev=dev[:36],fixed=train[160:192],transfer=test,paired=follow,transport=state,
                hybrid=hybrid)


def inspect(a):
    bank=feed(a.bank)['parts']['train']
    expected=populations(bank)
    arrays={k:v['records'] for k,v in feed(a.ledger)['datasets'].items()}
    if a.paired:arrays['paired']=feed(a.paired)['records']
    if a.transport:arrays['transport']=feed(a.transport)['records']
    if a.hybrid:arrays['hybrid']=feed(a.hybrid)['records']
    sample={}
    dimensions={}
    for k,rows in arrays.items():
        require([r['i'] for r in rows]==expected[k] and
              all(bank[r['i']]['digest']==r['parent'] for r in rows),'population identity')
        seen=dict(index={r['i'] for r in rows},source={r['parent'] for r in rows},
             semantic={bank[r['i']]['tag'] for r in rows},graphs={h for r in rows for h in r['metrics']})
        require(all(len(seen[y])==len(rows) for y in ('index','source','semantic')),'duplicates')
        sample[k]=seen
        dimensions[k]=dict(parents=len(rows),measured=sum(len(r['metrics']) for r in rows),
           distinct_aigs=len(seen['graphs']),families=dict(Counter(bank[r['i']]['family'] for r in rows)),
           source_list=sha(canonical(sorted(seen['source']))))
    overlap={}
    for k,j in combinations(sample,2):
        values={m:len(sample[k][m]&sample[j][m]) for m in sample[k]}
        require(not any(values[f] for f in ('index','source','semantic')),'shared parent')
        overlap['/'.join((k,j))]=values
    output=dict(dimensions=dimensions,overlap=overlap)
    if a.receipt:
        receipt=feed(a.receipt)
        calls=set(receipt['calls'])
        output['processor']=dict(source=receipt['source'],distinct=len(calls),
               same_measured_graph={k:len(calls&v['graphs']) for k,v in sample.items()})
    if a.api_log:
        require(a.interface,'supply the API receipt')
        api=feed(a.interface)
        timings={}
        entries=[]
        for row in a.api_log.read_text().splitlines():
            words=row.split()
            if len(words)==4 and words[1]=='ok':entries.append(words)
        for group in ('synthetic','processor'):
            if group not in api:continue
            arm=api[group]['methods']
            part,entries=entries[:len(arm)],entries[len(arm):]
            require({k for k,ok,h,t in part}==set(arm) and
                    all(arm[k]['hashes'][0].startswith(h) for k,ok,h,t in part),'interface log')
            values={k:float(t) for k,ok,h,t in part}
            timings[group]=dict(cpu_seconds=values,median=median(values.values()))
        require(not entries,'unexpected log entries')
        output['replayed_batches']=timings
    for name,path in [('synthetic',a.example_trace),('processor',a.source_trace)]:
        if not path:continue
        data=feed(path)
        trace=data['traces']
        require(len(trace)==3 and data['input_kind']==name and data['emitted']==3,'incomplete CLI')
        stats=trace[0]['stats']
        run=dict(policy=data['policy'],source=data['source'],flow=data['flow'],cpu=data['cpu'],
             wall=data['wall'],batch_cpu=stats['batch'],peak_kib=stats['peak'],planning_cpu=stats['planning_cpu'],
             internal_proof_cpu=sum(t['stats']['proof_cpu'] for t in trace),
             measurement_cpu=sum(t['stats'].get('measurement_cpu',0) for t in trace))
        output.setdefault('command_line',{})[name]=run
    a.out.write_bytes(canonical(output)+b'\n')
    print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','ledger','out'):p.add_argument(k,type=Path)
    for k in ('paired','transport','hybrid','receipt','interface','api-log','example-trace','source-trace'):
        p.add_argument('--'+k,type=Path)
    inspect(p.parse_args())

