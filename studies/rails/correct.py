"""Learn from the measured consequences of changes proposed in closed loop.

Each connected local intervention is paired with a change to the rest
of its network. Validate the exact commands and response graph hashes.
The off-policy and on-policy partitions use disjoint training parents.
"""
from fit_rails import (Path,json,sha,raw,argparse,db_open,zlib,load,require,library,
                       sample,examples,fit,torch,code as engine)
from onpolicy import protocol,materialize,organize,code as policy
from lattice import Network
import fit_rails
from unittest.mock import patch


def code():return sha(Path(__file__).read_bytes()+(engine()+policy()).encode())


def combined(a):
    train,valid,root=examples(a)
    source=a.extra
    book=load(a.book)
    lib=library()
    d=db_open(source)
    header=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(header==protocol(book,argparse.Namespace(model=a.model,span=a.span)),'collection')
    manifest=[code(),root,header]
    require(a.end<=a.start and a.start+a.count<=len(book['parts']['train']),'overlap')
    held_count=0
    for i in range(a.start,a.start+a.count):
        r=book['parts']['train'][i]
        tag=r['digest'],'train',i
        row=d.execute('select item from attempts where parent=? and fold=? and idx=?',tag).fetchone()
        require(row is not None,'incomplete experiment')
        v=json.loads(zlib.decompress(row[0]))
        item=v['item']
        require(sha(raw(item))==v['seal'] and r['digest']==v['parent']==item['parent'],'identity')
        b=materialize(r,lib,item['style'])
        w=organize(Network(r['width']-1,tuple(map(tuple,item['network']))))
        require(w.latent==item['latent'] and raw([b.cols,b.witness])==raw([item['cols'],item['witness']]),
                'circuit')
        require({p['graph'] for p in item['actions'].values()}==set(v['metrics']),'missing measurement')
        q=sample(w,b,v)
        held=int(r['digest'][:10],16)%7==0
        if held:held_count+=1
        (valid if held else train).append(q)
        manifest.append([r['digest'],v['seal'],sha(raw(v['metrics'])),held])
    print(len(train),len(valid),held_count,flush=True)
    return train,valid,sha(raw(manifest))


def run(a):
    model=a.model
    extra=a.extra
    # The metadata carries content fingerprints. Do not store local
    # paths in weights. Restore paths privately for the loader.
    a.model=sha(model.read_bytes())
    a.extra='interventions'
    def fetch(args):
        return combined(argparse.Namespace(**dict(vars(args),model=model,extra=extra)))
    with patch.object(fit_rails,'examples',fetch),patch.object(fit_rails,'code',code):
        fit(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','db','extra','model','out'):p.add_argument(key,type=Path)
    p.add_argument('--kind',choices=('full','fixed','topology','blind'),default='full')
    p.add_argument('--method',choices=('joint','no-interaction','shuffled','proxy'),default='joint')
    for k,v in dict(end=512,start=1024,count=512,span=9,seed=2738,hidden=80,rank=20,
                    batch=24,epochs=36,lr=.0015,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
