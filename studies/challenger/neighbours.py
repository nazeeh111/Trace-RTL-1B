"""Inspect local function overlap in spite of disjoint whole tables.

The four-bit semantic test ignores opcode order, aliases, word width,
embedding and independent flags outside the extracted word subproblem.
The union gives each function its own operand swap, making it especially
permissive. The nearest-table statistic permits only one global swap.
A processor entry, if explicitly supplied, is a development diagnostic.
"""
from audit_split import populations
from cohort import Site,processor,Path,sha,raw,require,read,json,argparse,torch
from workloads import profile
from statistics import median,mean


def signatures(values):
    return tuple(frozenset(profile(x,flip) for x in values) for flip in (False,True))


def score(spec,training):
    src=spec[0]
    distances=[]
    for i,forms in training.items():
        for alt in forms:
            j=len(alt&src)/len(alt|src)
            distances.append((j,-i,len(src-alt),len(alt-src)))
    best=max(distances)
    seen=frozenset().union(*(v for pair in training.values() for v in pair))
    return dict(unique=len(src),novel=len(src-seen),jaccard=best[0],nearest=-best[1],
                subset=any(v[2]==0 for v in distances),
                absent_from_nearest=best[2],extra_in_nearest=best[3])


def summary(rows):
    return dict(count=len(rows),new_function_sources=sum(v['novel']>0 for v in rows),
         all_operations_seen=sum(v['novel']==0 for v in rows),
         missing_mean=mean(v['novel'] for v in rows),median_jaccard=median(v['jaccard'] for v in rows),
         max_jaccard=max(v['jaccard'] for v in rows),
         subset_of_one=sum(v['subset'] for v in rows))


def run(a):
    torch.set_num_threads(1)
    bank=read(a.bank)['parts']['train']
    groups=populations(bank)
    functions={}
    for indices in groups.values():
        for i in indices:
            values=Site.synthetic(bank[i]).values
            functions[i]=s=signatures(values)
            require(sha(raw(min(map(sorted,s))))==bank[i]['tag'],'semantic tag changed')
    sources={}
    if a.development is not None:
        text=a.development.read_bytes()
        rec,taps,_=processor(text)
        site=Site.recovered(rec,taps)
        sources[sha(text)]=signatures(site.values)
    result={}
    for rule,indices in (('train',groups['train']),('all_fit',groups['train']+groups['dev']+groups['fixed'])):
        pool={i:functions[i] for i in indices}
        comparisons={}
        for name in ('transfer','paired','transport','hybrid'):
            records=[dict(i=i,**score(functions[i],pool)) for i in groups[name]]
            require(all(v['jaccard']<1. for v in records),'identical command set')
            comparisons[name]=dict(summary=summary(records),records=records)
            print(rule,name,comparisons[name]['summary'],flush=True)
        result[rule]=dict(inputs=sha(raw(indices)),comparisons=comparisons,
                        development={k:score(v,pool) for k,v in sources.items()})
    a.out.write_bytes(raw(result)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--development',type=Path)
    run(p.parse_args())

