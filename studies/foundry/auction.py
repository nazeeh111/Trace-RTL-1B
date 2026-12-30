"""Measure independent decisions, reusing identical forward passes per parent.

Group policies by weights, goal, beam parameters and input conditioning.
The first proposal, all decoded options and their word checks are then
identical. A second exact cache reuses whole batches of timing features,
in original graph order. Rerankers only receive their own options. Both
caches expire before the next parent. Each submission is charged for a
private execution of the stages it used, even on a cache hit. Record the
actual shared CPU bill separately. Never reuse implementation prices
until after all methods have committed their decisions.
"""
from playoff import (Path,sha,raw,cpu,time,require,asdict,nominees,validate,REFERENCE,
       all_codes,restore,tree,outcome,patch,argparse,defaultdict,Counter)
import playoff
import lanes

ENGINE=playoff.version


def version():
    return sha(Path(__file__).read_bytes()+ENGINE().encode())


class Batches:
    def __init__(self):
        self.encode=lanes.encode
        self.cache={}
        self.reused=0.
        self.count=Counter()

    def get(self,batch,timing):
        key=tuple(batch)
        self.count['calls']+=1
        if key in self.cache:
            data,cost=self.cache[key]
            self.reused+=cost
            self.count['reused']+=1
        else:
            t=cpu()
            data=self.encode(batch,timing)
            self.cache[key]=(data,cpu()-t)
        return data


def pools(author,values,width):
    start=cpu()
    head=author.options(values,width,author.decode(values,width,False)[0],True)
    first=cpu()-start
    rest,stats=author.decode(values,width,True)
    bag=author.options(values,width,rest,False)
    for k in head:bag.pop(k,None)
    full={**head,**bag}
    if full:validate(values,width,{k:row[0] for k,row in full.items()})
    stats=dict(first=first,graphs=len(full),cells=len(rest),pool=sha(raw(list(full))),
               states=stats.get('states',0),actions=stats.get('actions',0))
    stats['generate']=cpu()-start
    return next(iter(head),None),bag,full,stats


def price(author,head,bag,full,batches):
    t=cpu()
    batches.reused=0.
    with patch.object(lanes,'encode',batches.get):
        order,prices=author.rank(bag)
    choices=[]
    for k in [head]+(order+[None,None])[:2]:
        if not k:
            choices.append(None)
            continue
        g,block,shape,desc=full[k]
        if k in prices:desc=dict(desc,predicted=prices[k])
        choices.append((block,shape,g,desc))
    return choices,cpu()-t+batches.reused


def sample(r,policies,late,lib):
    values=restore(r)
    width=r['width']
    graphs={}
    groups={}
    costs={}
    t=cpu()
    wall=time.monotonic()
    book=dict(all_codes(values,width,'free',lib))
    anchor=[]
    for arm in REFERENCE:
        g=book[arm].graph(width,tree(width-1,'2'))
        key=sha(g.binary())
        graphs[key]=g
        anchor.append(dict(handle=key,raw=list(g.score()),choice=dict(arm=arm)))
    groups['reference']=anchor
    costs['reference']=dict(total=cpu()-t)
    blocks=defaultdict(list)
    for name,author in policies.items():
        config=asdict(author.policy)
        for field in ['decision','estimation']:del config[field]
        blocks[author.identity,raw(config)].append(name)
    batches=Batches()
    for names in blocks.values():
        head,bag,full,stats=pools(policies[names[0]],values,width)
        for name in names:
            author=policies[name]
            offers,ranking=price(author,head,bag,full,batches)
            used=stats['generate']+ranking
            costs[name]=dict(total=used,ranking=ranking,**stats)
            if used>late:
                groups[name]=[None]*3
                costs[name].update(excluded='late')
                continue
            for item in offers:
                if item is None:continue
                g=item[2]
                graphs[sha(g.binary())]=g
            groups[name]=nominees(author,offers,values,width)
        del bag,full
    p=cpu()
    proof=validate(values,width,graphs)
    q=cpu()
    measurements=outcome(graphs)
    return dict(parent=r['digest'],family=r['family'],width=width,choices=groups,costs=costs,
        fingerprints=sha(raw(groups)),prices=measurements,proof=proof,propose=p-t,validate=q-p,
        map=cpu()-q,total=cpu()-t,wall=time.monotonic()-wall,
        charges=dict(distinct=len(blocks),arms=len(policies),batches=dict(batches.count),
                     private=sum(info['total'] for info in costs.values())))


def run(a):
    with patch.object(playoff,'version',version),patch.object(playoff,'sample',sample):
        playoff.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','material'):p.add_argument(key,type=Path)
    p.add_argument('--split',choices=('train','selection','transfer'))
    p.add_argument('--db',type=Path)
    p.add_argument('--register',action='store_true')
    for key,v in dict(shard=0,workers=1,count=0).items():p.add_argument('--'+key,type=int,default=v)
    p.add_argument('--arms',nargs='+')
    run(p.parse_args())
