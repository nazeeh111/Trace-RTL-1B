"""Exposed program benchmark for two-site editing.

Start from a common cut cover chosen without implementation results.
Each method can offer at most three additional complete programs.
Give every method the same verified starting circuit as a fallback.
A relation can accept several output pairs. Only the separate closed
benchmark requires equality to one complete reference function.
"""
import bench
from bench import (raw,sha,Path,cpu,np,torch,tools,freeze,open_source,read,create,
    commit,task,program,landscape,solution,prices,validate,check,asdict,argparse,
    resource,Counter,defaultdict,json)
from edit_search import (solve,Rule,Budget,restore,token,mapcuts,describe,splice)
from gate_writer import GateWriter,TREATMENTS
import edit_search


def code():
    return sha(Path(__file__).read_bytes()+(bench.code()+edit_search.code()).encode())


def catalog():
    return {
        'cover':(None,None,None),
        'contract':(None,Rule('contract','area'),Budget()),
        'level':(None,Rule('level','area'),Budget()),
        'cheap':(None,Rule('contract','cost'),Budget()),
        'random':(None,Rule('random','random'),Budget()),
        'random_cut':(None,Rule('random','area'),Budget()),
        'wide':(None,Rule('contract','area'),Budget(locations=45)),
        'greedy':(None,Rule('contract','area',greedy=True),Budget()),
        'direct':('late',Rule(direct=True),Budget()),
        'empty':('empty',Rule(),Budget()),
        'location':('late',Rule(choose='area'),Budget()),
        'choose':('late',Rule(place='contract'),Budget()),
        'short':('late',Rule(greedy=True),Budget()),
        'scramble':('late',Rule(place='permuted'),Budget()),
        'hybrid':('late',Rule(choose='mixed'),Budget()),
        'propose':('late',Rule(choose='likelihood'),Budget()),
        'value':('late',Rule(choose='value'),Budget()),
        **{m:(m,Rule(),Budget()) for m in TREATMENTS},
    }


def models(a,policies):
    table={}
    receipts={}
    sources=set()
    for mode in sorted(set(v[0] for v in policies.values() if v[0])):
        if mode=='empty':
            torch.manual_seed(a.seed)
            table[mode]=edit_search.editor_fit.bytes_model(GateWriter(a.width,a.layers,'late')).eval()
            receipts[mode]=dict(mode=mode,width=a.width,layers=a.layers,seed=a.seed)
            continue
        d=a.models/(mode+'-'+str(a.seed))
        file=d/'net.int8.safetensors'
        model,h=restore(file)
        receipt=json.loads((d/'training.json').read_bytes())
        digest=sha(file.read_bytes())
        cfg=h['config']
        check(digest==receipt['files'][file.name] and h['epoch']==cfg['epochs'] and
              receipt['config']==cfg and cfg['seed']==a.seed and cfg['mode']==mode and
              h['format']=='int8' and (a.smoke or not cfg['smoke']) and
              (h['spec']['width'],h['spec']['layers'])==(a.width,a.layers),'weight identity')
        sources.add(cfg['corpus'])
        table[mode]=model
        receipts[mode]=dict(hash=digest,header=h)
    check(len(sources)<=1,'mixed training sets')
    return table,receipts


def start(p,item):
    n=len(p.inputs)
    pool=[solution(w) for w in item['programs']]
    check(all(w.verify(p)==w and len(w.gates)<=10 for w in pool),'pool')
    costs=mapcuts([(n,w) for w in pool],4)
    return [pool[i] for i in sorted(range(len(pool)),key=lambda i:(
        float(costs[i,0]),pool[i].charge(),token(n,pool[i])))]


def replay_chain(p,w,chain):
    for change in chain:
        rows=describe(p,w).rows
        h=next(r for r in rows if (r.i,r.j)==change.at)
        check(splice(p,w,h,change.move)==change.gate,'edit does not replay')
        w=change.gate
    return w


def generate(items,policies,nets):
    stats=defaultdict(Counter)
    rows=[]
    trails=[]
    graphs={}
    for item in items:
        p=task(item['profile'])[1]
        t=cpu()
        pool=start(p,item)
        if not pool:
            cost=cpu()-t
            choices={'parent':[],**{name:[] for name in policies}}
            rows.append(dict(key=sha(raw(item['profile'][:2])),choices=choices))
            trails.append({})
            for label in choices:
                stats[label].update(charged=cost,submitted=0,queries=1,programs=0)
            continue
        w=pool[0]
        setup=cpu()-t
        choices={'parent':[w]}
        paths={}
        for label,(mode,rule,plan) in policies.items():
            if rule is None:
                # Use up to three other entries from the original pool.
                cand=list(dict.fromkeys(z for z in pool if z!=w))[:3]
                q=dict(tries=len(pool),rebuilt=len(pool),total_cpu=0.)
            else:
                chains,q=solve(p,w,nets.get(mode),rule,plan)
                cand=[replay_chain(p,w,z) for z in chains]
                paths[label]=[[v.describe() for v in z] for z in chains]
            check(len(cand)==len(set(cand))<=3 and w not in cand,'ticket duplication')
            choices[label]=cand
            stats[label].update(q)
            stats[label].update(charged=setup+q.get('total_cpu',0.),setup=setup,
                  submitted=len(cand),queries=1,programs=q.get('rebuilt',0))
        stats['parent'].update(charged=setup,submitted=1,queries=1,programs=len(pool))
        signed={}
        for label,cand in choices.items():
            signed[label]=[]
            for z in cand:
                entry,g=program(p,z)
                signed[label].append(entry)
                if g:graphs[entry['graph']]=g
        rows.append(dict(key=sha(raw(item['profile'][:2])),choices=signed))
        trails.append(paths)
    return rows,stats,graphs,trails


def analyze(b,items,policies):
    counts=validate(b,items,{'parent',*policies})
    for row,trail,q in zip(b['rows'],b['trails'],items,strict=True):
        def area(entry):
            if entry['graph'] is None:return 0.
            x,s,h=b['metrics'][entry['graph']]
            return x if s>=0 else None
        if not row['choices']['parent']:
            check(not q['programs'] and not trail and not any(row['choices'].values()),'unreported start')
            for label in row['choices']:
                counts[label].update(missing=1,bad_parent=1,no_start=1)
            continue
        parent=row['choices']['parent'][0]
        base=area(parent)
        for label,cand in row['choices'].items():
            c=counts[label]
            if label in trail:
                check(len(cand)==len(trail[label]) and all(path and
                      raw(path[-1]['program'])==raw(z['solution']) for z,path in
                      zip(cand,trail[label],strict=True)),'path coverage')
            xs=[area(x) for x in cand]
            c.update(late=xs.count(None),missing=int(not cand))
            if base is None or base<=0:
                c.update(bad_parent=1)
                continue
            c.update(active=1,original=base)
            for k,prefix in [(1,'first_'),(3,'best_')]:
                val,j=min([(base,-1)]+[(v,h) for h,v in enumerate(xs[:k]) if v is not None])
                c[prefix+'kept']+=val
                c[prefix+'gain']+=100*(1-val/base)
                c[prefix+'wins']+=int(j>=0)
                if j>=0 and label in trail and len(trail[label][j])>1:
                    c[prefix+'second']+=1
            if xs and xs[0] is not None:
                c.update(raw_n=1,raw_gain=100*(1-xs[0]/base))
    for label,c in counts.items():
        for k in ('invalid','joined','queried','strict','tries','observed'):
            c[k]+=b['counts'][label].get(k,0)
    return counts


def report(c):
    n=max(c['n'],1)
    return dict(n=c['n'],active=c['active'],tickets=c['tickets'],miss=c['missing'],empty=c['no_start'],
            late=c['late'],first=c['first_gain']/n,best=c['best_gain']/n,
            wins=[c['first_wins'],c['best_wins']],second=c['best_second'],
            raw=c['raw_gain']/max(c['raw_n'],1),raw_n=c['raw_n'],cpu=c['cpu'],
            invalid=c['invalid'],queried=c['queried'],joined=c['joined'],
            programs=c['programs'],area=c['best_kept'],original=c['original'])


def execute(a):
    freeze()
    t=cpu()
    check(1<=a.groups<=24 and (not a.smoke or a.groups<=3) and
          len(set(a.arms))==len(a.arms)>0,'range')
    source,header=open_source(a.root/'forest/pool85.sqlite')
    check(header['code']==landscape.code() and header['settings']==dict(
        seed=6703,slots=128,start=1024,step=8,steps=10,stop=1216,take=16,width=64),'archive')
    policies={k:catalog()[k] for k in a.arms}
    nets,receipts=models(a,policies)
    spec={k:[s,asdict(r) if r else None,asdict(b) if b else None] for k,(s,r,b) in policies.items()}
    cfg=dict(source=header,engine=code(),policies=spec,models=receipts,seed=a.seed,
             development=True,smoke=a.smoke,hardware=tools())
    target=create(a.output,cfg)
    print('plan',sha(raw(cfg)),cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)
    summary=defaultdict(Counter)
    seen=set()
    cost=Counter()
    for i in range(1024,1024+8*a.groups,8):
        items=read(source,i)['rows']
        b=read(target,i)
        if b is None:
            rows,counts,graphs,trails=generate(items,policies,nets)
            t0=cpu()
            values=prices(graphs,48)
            b=dict(rows=rows,counts=counts,metrics=values,trails=trails,implementation_cpu=cpu()-t0)
            analyze(b,items,policies)
            commit(target,i,b)
        for j in b['rows']:
            check(j['key'] not in seen,'repeated root')
            seen.add(j['key'])
        for label,c in analyze(b,items,policies).items():summary[label].update(c)
        cost.update(map_cpu=b['implementation_cpu'],graphs=len(b['metrics']))
        print('group',i,len(seen),dict(cost),{k:round(report(v)['best'],3) for k,v in summary.items()},
              round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    for k,c in summary.items():print(k,report(c),flush=True)
    source.close()
    target.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('root','models','output'):ap.add_argument(k,type=Path)
    for k,v in dict(seed=10861,groups=24,width=48,layers=2).items():
        ap.add_argument('--'+k,type=int,default=v)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--arms',nargs='+',choices=tuple(catalog()),default=list(catalog()))
    execute(ap.parse_args())
