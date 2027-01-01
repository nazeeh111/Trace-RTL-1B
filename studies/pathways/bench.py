"""Measured diagnostic on an older challenge set of 384 internal programs.

No learning or selection on measured implementation outcomes in this
script. The diagnostic is exposed. Every method nominates its complete
list before opening the map cache for that group. The map cache is
shared only to avoid charging identical verification work twice.
"""
from wire_search import (sha,raw,check,np,cpu,resource,Counter,defaultdict,freeze,
    json,Path,torch,argparse,portable,task,Strategy,asdict,network,weights,
    price_model,offers,choose,MODES,nominate)
from construction import Blueprint
from proposals import read,create,commit,tools,solution,graph,prices,verify_word
from teaching import open_source
from dataclasses import replace
from specification import signed
import wire_search,landscape
import gzip,zlib,itertools,sqlite3


def code():return sha(Path(__file__).read_bytes()+wire_search.code().encode())


def contestants(a):
    arms={
        'beam':Strategy('direct',0,0,rank='cut4'),
        'network':Strategy('direct',0,0),
        'dual':Strategy('dual',0,0,rank='cut4'),
        'dualnet':Strategy('dual',0,0),
        'v4':Strategy('direct',0,16),
        'v4cut':Strategy('direct',0,16,rank='cut4'),
        'root':Strategy('guided',144,16,control='logits'),
        'root_project':Strategy('project',0,0,control='logits'),
        'shuffled':Strategy(control='permute'),
        'no_care':Strategy(control='no_care'),
        'uniform':Strategy(control='uniform'),
        'guided':Strategy(),
        'guidedcut':Strategy(rank='cut4'),
        'compiled':Strategy('compiled',0,0),
        'project':Strategy('project',0,0),
        'hybrid':Strategy('hybrid',144,16),
        'mixed':Strategy('prefix',144,16),
        'independent':Strategy(root=0),
        'random':Strategy(),
    }
    for q in (56,288):arms['gain'+str(q)]=Strategy(gain=q)
    for mode in MODES:arms['guide_'+mode]=Strategy()
    check(len(a.arms)==len(set(a.arms))>0,'duplicated policy')
    return {k:arms[k] for k in a.arms}


def prepare(a,strategies):
    book={}
    nets={}
    torch.manual_seed(a.seed)
    from policy import bytes_model
    blank=bytes_model(Blueprint(width=48))
    for arm,d in strategies.items():
        if d.kind in ('direct','dual') or d.control=='logits':continue
        if arm=='random' or a.dry:continue
        mode=arm[6:] if arm.startswith('guide_') else 'full'
        path=a.standalone if mode=='scratch' and a.standalone else a.models
        if mode not in book:
            net,tag=weights(path,mode,a.seed,not a.smoke)
            book[mode]=tag
            nets[mode]=net
    return nets,book,blank


def program(p,w):
    n=len(p.inputs)
    verify_word(p,w,p.inputs[:2])
    g=graph(n,w,4)
    tag=sha(g.binary()) if g else None
    return dict(solution=portable(w),graph=tag),g


def generate(items,strategies,nets,blank,critic,actor,a):
    # Cache exact repeats of a request to share the *same* candidate
    # set across rank controls. Charge both replayed calls in full.
    batch=[task(q['profile'])[1] for q in items]
    segments=defaultdict(list)
    for i,p in enumerate(batch):segments[len(p.inputs)].append(i)
    portfolio=defaultdict(list)
    stats={}
    cached={}
    for label,s in strategies.items():
        s.validate()
        mode=label[6:] if label.startswith('guide_') else 'full'
        if label=='random' or a.dry:mode='empty'
        key=(mode,replace(s,rank='network'))
        if key not in cached:
            tally=Counter()
            choices=[None]*len(batch)
            t=cpu()
            for n,indices in sorted(segments.items()):
                z=[batch[j] for j in indices]
                pools,base,count,cost=offers(z,10,actor,nets.get(mode,blank),s,
                                         MODES.get(mode,(0,True))[1])
                tally.update(cost)
                for j,v,b in zip(indices,pools,base,strict=True):
                    if label in ('beam','network'):
                        ref=[solution(w) for w in items[j]['programs']]
                        expected=[ref[k] for k in items[j]['baseline']]
                        check(ref==v and b==expected,'beam differs from published solver')
                    choices[j]=(v,b)
            tally['search_cpu']=cpu()-t
            cached[key]=(choices,tally)
        pairs,cost=cached[key]
        pools,base=zip(*pairs)
        t=cpu()
        sold=choose([(p,10) for p in batch],pools,base,s,critic,4)
        timer=cpu()-t
        stats[label]=dict(cost)
        stats[label].update(rank_cpu=timer,charged=cost['search_cpu']+timer,
                            submitted=sum(map(len,sold)))
        for p,programs in zip(batch,sold,strict=True):
            check(len(programs)==len(set(programs))<=3 and all(w.verify(p)==w for w in programs),
                  'bad nomination')
            portfolio[label].append(programs)
    rows=[]
    graphs={}
    for j,(p,item) in enumerate(zip(batch,items,strict=True)):
        choices={}
        for label,proposals in portfolio.items():
            r=[]
            for w in proposals[j]:
                entry,g=program(p,w)
                r.append(entry)
                if g:graphs[entry['graph']]=g
            choices[label]=r
        rows.append(dict(key=sha(raw(item['profile'][:2])),choices=choices))
    return rows,stats,graphs


def validate(batch,items,strategies):
    values=batch['metrics']
    seen=set()
    counts=defaultdict(Counter)
    for row,q in zip(batch['rows'],items,strict=True):
        p=task(q['profile'])[1]
        check(row['key']==sha(raw(q['profile'][:2])) and set(row['choices'])==set(strategies),
              'incomplete evaluation')
        for key,v in row['choices'].items():
            check(len(v)<=3,'submission cap')
            good=[]
            for j,w in enumerate(v):
                z=solution(w['solution'])
                entry,g=program(p,z)
                check(raw(entry)==raw(w),'changed witness')
                if g:
                    seen.add(entry['graph'])
                    area,slack,h=values[w['graph']]
                    check(area>0 and -100<slack<=2 and len(h)==64,'missing price')
                else:area,slack=0.,2.
                if slack>=0:good.append((area,j))
            c=counts[key]
            c.update(n=1,answered=int(bool(good)),miss=int(not v),tickets=len(v))
            if good:
                if good[0][1]==0:c.update(first=good[0][0],ok_first=1)
                c['best']+=min(good)[0]
    check(set(values)==seen,'unused or missing implementation')
    for label,s in batch['counts'].items():
        c=counts[label]
        check(c['tickets']==s['submitted'] and c['n']==s['queries'],'wrong charges')
        c.update(cpu=s['charged'],programs=s['programs'])
    return counts

def run(a):
    freeze()
    start=cpu()
    source,header=open_source(a.root/'forest/pool85.sqlite')
    check(header['code']==landscape.code() and header['settings']==dict(
      seed=6703,slots=128,start=1024,step=8,steps=10,stop=1216,take=16,width=64),'challenge archive')
    spec=contestants(a)
    nets,hashes,blank=prepare(a,spec)
    critic=price_model(a.root)
    actor=network(a.root)
    cfg=dict(source=header,code=code(),v4=actor.model.metadata,models=hashes,seed=a.seed,
             price=critic.refs,arms={k:asdict(v) for k,v in spec.items()},
             hardware=tools(),development=True,dry=a.dry,smoke=a.smoke)
    print('plan',sha(raw(cfg)),cpu()-start,resource.getrusage(0).ru_maxrss,flush=True)
    target=create(a.output,cfg)
    summary=defaultdict(Counter)
    for i in range(1024,1024+8*a.groups,8):
        items=read(source,i)['rows']
        batch=read(target,i)
        if batch is None:
            rows,tables,graphs=generate(items,spec,nets,blank,critic,actor,a)
            t=cpu()
            values=prices(graphs,48)
            batch=dict(rows=rows,counts=tables,metrics=values,implementation_cpu=cpu()-t)
            validate(batch,items,spec)
            commit(target,i,batch)
        metrics=validate(batch,items,spec)
        for label,record in metrics.items():summary[label].update(record)
        print(i,len(batch['metrics']),{k:(v['answered'],round(v['best'],3)) for k,v in summary.items()},
             round(cpu()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
    for k,v in summary.items():print(k,dict(v),flush=True)
    source.close()
    target.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('root','models','output'):ap.add_argument(k,type=Path)
    ap.add_argument('--standalone',type=Path)
    ap.add_argument('--seed',type=int,default=5741)
    ap.add_argument('--groups',type=int,default=24)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--dry',action='store_true')
    ap.add_argument('--arms',nargs='+',default=['beam','network','dual','v4','v4cut','root','guided',
                       'guidedcut','shuffled','no_care','project','hybrid','random'])
    a=ap.parse_args()
    check(1<=a.groups<=24 and (not (a.smoke or a.dry) or a.groups<=3),'range')
    run(a)
