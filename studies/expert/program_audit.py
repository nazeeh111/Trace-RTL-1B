"""Paired replay of live-wire decoders on fixed generated relations.

The bundle contains policy identities, complete programs, pruned prefixes,
signed charges, counts and CPU timings. It is not a mapped area report.
"""
from paired import panel,DATA
from trajectories import base,code,replay,patch,Path,sha,check
from beam_trial import Counter,np,json,gzip,torch,dump
import re
import argparse


def load(path):
    blob=path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.name.endswith('.gz') else blob)


def write(path,obj):
    text=dump(obj)
    path.write_bytes(gzip.compress(text,mtime=0) if path.name.endswith('.gz') else text+b'\n')


def pack(directory):
    result={}
    for sub in sorted(directory.glob('*/report.json')):
        folder=sub.parent
        name=folder.name
        stat=load(sub)
        cfg=stat['config']
        check(base.dump(cfg)==(folder/'config.json').read_bytes(),'wrong settings')
        blocks=[]
        for offset in range(0,cfg['count'],cfg['batch']):
            file=folder/('%05d.json.gz'%offset)
            row=load(file)
            check(sha(file.read_bytes())==stat['blocks'][file.name] and
                  sha(base.dump(cfg))==row['token'] and row['offset']==offset and
                  row['checksum']==sha(base.dump(row['record'])),'interrupted batch')
            blocks.append(row['record'])
        item={k:v for k,v in stat.items() if k!='blocks'}
        item['programs']=blocks
        result[name]=item
    return result


def validate(data):
    ordered=panel()
    def use(path,stop,fold,count):
        check((stop,fold,count)==(1190,'dev',3072),'source settings')
        yield from ordered
    with patch.object(base,'batches',use):rows,sig=base.data(None,3072)
    check(sig==DATA,'source digest')
    groups=sorted({v[1] for v in rows})
    index={k:i for i,k in enumerate(groups)}
    sizes=np.zeros((len(groups),2),np.float64)
    for _,parent,_,_,price in rows:sizes[index[parent]]+=[1,price]
    summary={}
    values={}
    plans=set()
    arms=set()
    binding={}
    check(data,'empty study')
    for label,book in sorted(data.items()):
        cfg=book['config']
        arm=cfg['name']
        w,l,e,b=(cfg[k] for k in ('width','limit','extra','batch'))
        plan=f'{w}x{l}x{e}'
        check(label==f'{arm}-{plan}' and re.fullmatch('[A-Za-z0-9]+',arm) and
              cfg['code']==code() and cfg['data']==sig and cfg['count']==len(rows) and
              1<=b<=512 and 0<w<=24 and 0<l<=10 and 0<=e<=2 and (w>1 or e==0),'config')
        check(binding.setdefault(arm,cfg['policy'])==cfg['policy'],'model changed between budgets')
        plans.add(plan)
        arms.add(arm)
        totals=Counter()
        time=Counter()
        heads=Counter()
        routes=Counter()
        decoder=Counter()
        by=np.zeros((len(groups),3),np.float64)
        for j,block in zip(range(0,len(rows),b),book['programs'],strict=True):
            subset=rows[j:j+b]
            replay(block,subset,w,l,e)
            totals.update(block['counts'])
            time.update({k:block[k] for k in ('cpu','wall','proposal_cpu')})
            heads.update(block['policy'])
            routes.update(block['routes'])
            decoder.update(block['decoder'])
            for key,parent,_,_,price in subset:
                _,steps,q,sent,out=block['rows'][key]
                if sent is not None:by[index[parent]]+=[1,max(0,price-out),price-out]
        check(dict(totals)==book['totals'] and dict(time)==book['cost'] and
              totals['tasks']==3072 and totals['original']==int(sizes[:,1].sum()) and
              totals['valid']==by[:,0].sum() and totals['saved']==by[:,1].sum() and
              totals['delta']==by[:,2].sum() and dict(decoder)==book['decoder'] and
              dict(heads)==book['heads'] and sum(routes.values())==book['routed_states'] and
              len(routes)==book['paths_used'] and book['gpu_seconds']==0,'totals')
        values[arm,plan]=by
        summary[label]=dict(totals=totals,cpu=time['proposal_cpu'],seconds=time['wall'],
                   peak=book['peak_kib'],expanded=decoder['expanded'])
        print(label,totals['valid'],totals['saved'],totals['delta'],round(time['proposal_cpu'],4),flush=True)
    check(len(values)==len(arms)*len(plans),'unmatched workloads')
    return summary,values,plans,arms,sizes,binding


def compare(data,references,repeats=10000):
    stats,values,settings,arms,scale,policies=validate(data)
    rng=np.random.default_rng(8611)
    n=len(scale)
    mult=rng.multinomial(n,[1/n]*n,size=repeats).astype(np.float64)
    denom=mult@scale[:,[0,1,1]]
    sums=scale[:,[0,1,1]].sum(0)
    intervals={}
    for plan in sorted(settings):
        for ref in references:
            check(ref in arms,'unknown reference')
            for arm in sorted(arms):
                gap=values[arm,plan]-values[ref,plan]
                ci=np.percentile((mult@gap)/denom,[2.5,97.5],axis=0)
                intervals[f'{plan}-{arm}-vs-{ref}']=dict(delta=(gap.sum(0)/sums).tolist(),ci=ci.tolist())
    return dict(version=sha(Path(__file__).read_bytes()),rows=stats,policies=policies,
                metrics=['valid','saved','net'],bootstrap=dict(repeats=repeats,parents=n,seed=8611),
                contrasts=intervals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('--build',type=Path)
    p.add_argument('--references',nargs='+',default=['cells','imitation','price','disabled'])
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.build:write(a.bundle,pack(a.build))
    data=load(a.bundle)
    metrics=compare(data,a.references)
    metrics['bundle']=sha(a.bundle.read_bytes())
    if a.build:write(a.report,metrics)
    else:check(dump(load(a.report))==dump(metrics),'changed summary')
