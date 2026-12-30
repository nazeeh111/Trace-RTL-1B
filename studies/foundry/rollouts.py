"""Intervene on a complete arithmetic cell and pay for the assembled word.

All nomination rules and circuit structures are applied before the
first implementation observation. The only training inputs are frozen
synthetic instruction sets, position, and independently executable graph
prefixes. The reserved splits are inaccessible to this collection tool.
"""
from decode_cells import (Path,sys,sha,raw,torch,np,json,Counter,resource,time,cpu,require,
    argparse,pack,unpack,read,restore,gen,Decoder,Instantiated,
    bind,boot,Scan,tree,challenge,decode,stream,outcome_set,END,fee,code as source,factors)
from play import db_open,fetch,zlib,validate,outcome,stamp,code as binding
from twoport import all_codes,library
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+(source()+binding()).encode())


class Bank:
    def __init__(self,corpus,model):
        require(sha(corpus.read_bytes())==model.header['corpus'],'bank identity')
        with np.load(corpus,allow_pickle=False) as f:
            require(json.loads(f['meta'].tobytes())['modes']==model.header['modes'],'alphabet')
            fit=f['family'][:,0]>=26
            self.full={bytes(group) for group in f['family']}
            self.family={bytes(group) for group in f['family'][fit]}
            self.x=f['x'][fit]
            self.copy={bytes(tokens[tokens!=END]) for tokens in self.x}
            self.caps=gen.tasks(f['z'])[fit]
            self.price=fee(f['fee'])[fit]
        self.order=np.argsort(self.price,kind='stable')

    def lookup(self,goal,count):
        ids=self.order[self.caps[self.order]&goal==goal]
        return [(pack(decode(bytes(v[v!=END]))),int(self.price[ix])) for ix in ids[:count]
                     for v in (self.x[ix],)]

    def describe(self,key):
        tokens=stream(unpack(key))[0]
        fq=bytes.fromhex(sha(outcome_set(key)))
        return dict(syntax=tokens in self.copy,known=fq in self.family,seen=fq in self.full,
                    signature=fq.hex(),program=sha(tokens))


def pool(model,bank,v,a):
    target=model.target(v)
    require(target!=0,'outside vocabulary')
    seed=a.seed+int(sha(raw(target))[:8],16)
    t=cpu()
    (bag,),stats=model.draw([target],a.draws,seed)
    stats['sampling']=cpu()-t
    t=cpu()
    pulled=bank.lookup(target,max(a.keep*4,12))
    stats['lookup']=cpu()-t
    rows={}
    for key,(draw,price,logp) in bag.items():
        rows[key]=dict(draw=draw,fee=price,prob=logp,**bank.describe(key))
    for k,(key,price) in enumerate(pulled):
        row=rows.setdefault(key,dict(fee=price,**bank.describe(key)))
        require(row['fee']==price and row['known'],'inconsistent retrieval')
        row['rank']=k
    notes=sorted(rows,key=lambda k:(rows[k]['fee'],rows[k].get('draw',100000),k))
    first=list(bag.keys())[:1]
    express=[k for k in notes if k in bag]
    new=[k for k in express if not rows[k]['seen']]
    seeded=[k for k,v in pulled]
    choices={k:s[:a.keep] for k,s in [('sample',express),('novel',new),('retrieve',seeded)]}
    choices['greedy']=first if first and rows[first[0]]['draw']==0 else []
    # Keep one unscreened, uniformly drawn, valid proposal as well.
    rng=np.random.default_rng(seed)
    choices['explore']=[express[int(rng.integers(len(express)))]] if express else []
    table={}
    for k,values in choices.items():
        for ix,key in enumerate(values):
            rec=table.setdefault(key,dict(rows[key],roles={}))
            rec['roles'][k]=ix
    stats.update(target=target,pool=len(table),fresh=len(new),complete=len(bag))
    return table,stats


def options(v,w,key):
    cell,proof=bind(v,key)
    n=len(factors(cell.rule))
    if not n:
        yield cell.graph(w,tree(w-1,'2')),dict(layout='2',phase=None,encoding=0),proof
    else:
        for phase,k in ((n,1),(n-1,1)):
            vote=Scan(cell,phase,k)
            yield vote.graph(w,'2'),dict(layout='2',phase=phase,encoding=k),proof


def proposal(row,model,bank,a,lib):
    v=restore(row)
    w=row['width']
    table,stats=pool(model,bank,v,a)
    graphs={}
    actions=[]
    def append(g,meta):
        key=sha(g.binary())
        graphs[key]=g
        actions.append(dict(meta,graph=key,raw=g.score()))
    for key,meta in table.items():
        for g,sketch,receipt in options(v,w,key):
            append(g,dict(form=key.hex(),offer=meta,layout=sketch,pins=receipt))
    fixed=dict(all_codes(v,w,'free',lib))
    for name in ('flat1','flat2','static'):
        append(fixed[name].graph(w,tree(w-1,'2')),dict(reference=name))
    return v,actions,graphs,stats


def sample(row,model,bank,a,lib):
    start=cpu()
    v,actions,graphs,stats=proposal(row,model,bank,a,lib)
    prepared=cpu()
    proof=validate(v,row['width'],graphs)
    begin=cpu()
    prices=outcome(graphs)
    elapsed=cpu()
    return dict(parent=row['digest'],family=row['family'],width=row['width'],proposals=actions,
         choices=sha(raw(actions)),stats=stats,prices=prices,nodes=proof,proposal_s=prepared-start,
         proof_s=begin-prepared,map_s=elapsed-begin,cpu=elapsed-start)


def tally(r,total):
    prices=r['prices']
    require(sha(raw(r['proposals']))==r['choices'] and set(prices)==
            set(v['graph'] for v in r['proposals']),'outcome receipt')
    seen={}
    for v in r['proposals']:
        price=prices[v['graph']]
        if price.get('slack',-1.)<0.:continue
        labels=['base'] if 'reference' in v else list(v['offer']['roles'])
        for k in labels:seen[k]=min(seen.get(k,1.e9),price['area'])
    total.update(words=1,graphs=len(prices),proposals=len(r['proposals']),
             generated=r['stats']['complete'],novel=r['stats']['fresh'],
             late=sum('area' in v and v['slack']<0 for v in prices.values()),
             errors=sum('error' in v for v in prices.values()),cpu=r['cpu'],mapper=r['map_s'])
    if 'base' not in seen:return
    base=seen['base']
    total['covered']+=1
    for method in ('retrieve','sample','novel'):
        x=seen.get(method,base)
        total.update({method+'_wins':int(x<base),method+'_area':max(0,base-x)})
    best=min(base,seen.get('retrieve',base))
    total.update(base=base,better=int(seen.get('novel',best)<best),
                additional=max(0,best-seen.get('novel',best)))


def main(a):
    boot()
    start=cpu()
    model=Decoder(a.net)
    bank=Bank(a.corpus,model)
    book=read(a.book)
    data=book['parts']['train']
    require(0<=a.start<a.end<=len(data) and 1<=a.step<=32 and 1<=a.keep<=8,'budget')
    header=dict(engine=code(),book=sha(raw(book)),model=model.digest,bank=model.header['corpus'],
        draws=a.draws,keep=a.keep,seed=a.seed,technology=stamp(),scope='train')
    lib=library()
    print('training',sha(raw(header)),len(bank.family),round(cpu()-start,5),flush=True)
    db=db_open(a.out,header)
    counts=Counter()
    for i in range(a.start,a.end,a.step):
        row=data[i]
        id=row['digest'],'train',i
        r=fetch(db,id)
        if r is None:
            r=sample(row,model,bank,a,lib)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*id,zlib.compress(raw(r),4)))
        require(r['parent']==id[0],'wrong parent')
        tally(r,counts)
        print(i,{k:round(v,4) for k,v in counts.items()},round(cpu()-start,4),
                resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('net','book','corpus','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,step=1,end=256,draws=64,keep=2,seed=90127).items():
        p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
