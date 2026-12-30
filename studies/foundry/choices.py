"""Turn mapped word variants into supervised writing lessons.

The complete list of proposals is fixed before seeing the first
implementation. A small late circuit is a negative example. Only
synthetic training rows enter this learning experiment.
"""
from curriculum import (Path,sha,raw,json,require,Decoder,read,restore,np,cpu,boot,resource,gen,
        Counter,defaultdict,digest,argparse,materialize,strata,normalize,code as syntax)
from rollouts import (code as collecting,stamp,fetch,proposal,library,validate,unpack,pack,Bank,
         bind,options,challenge)
from types import SimpleNamespace
import torch,os,sqlite3


def code():return sha(Path(__file__).read_bytes()+(collecting()+syntax()).encode())


def signature(modes,values,width):
    # Width, selector count, and fraction of possible operations requested.
    require(2<=width<=64 and len(values)>1 and not len(values)&(len(values)-1),'word format')
    count=len(set(map(challenge,values)))
    active=len(values).bit_length()-1
    return [(width-24.)/16.,(active-4.)/4.,count/len(modes)-.5]


def open_read(path):
    c=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=90)
    cfg=json.loads(c.execute('select config from header').fetchone()[0])
    return c,cfg


def quality(area,slack,width):
    require(area>0 and np.isfinite(area) and np.isfinite(slack) and slack<2.,'implementation')
    return (int(slack<0),area if slack>=0 else -slack,abs(slack),area/width)


def examples(ledger,book,model,bank,end,replay):
    data,cfg=open_read(ledger)
    require(cfg['book']==sha(raw(book)) and cfg['model']==model.digest
        and cfg['engine']==collecting() and cfg['technology']==stamp() and cfg['scope']=='train',
        'mismatched archive')
    goals,partition=strata(book,model)
    params=SimpleNamespace(**cfg)
    if replay:lib=library()
    seen=set()
    totals=Counter()
    archive=[]
    tags=[]
    for i,row in enumerate(book['parts']['train'][:end]):
        r=fetch(data,(row['digest'],'train',i))
        require(r['width']==row['width'] and r['family']==row['family'] and r['parent']==row['digest']
                and r['choices']==sha(raw(r['proposals'])) and
                set(r['prices'])=={v['graph'] for v in r['proposals']},'altered example')
        v=restore(row)
        width=row['width']
        q=model.target(v)
        require(q and q==r['stats']['target'],'changed task')
        if replay:
            restored,actions,graphs,_=proposal(row,model,bank,params,lib)
            require(restored==v and sha(raw(actions))==r['choices'] and set(graphs)==set(r['prices']),
                    'changed programs')
            validate(v,width,graphs)
        tags.append(sha(raw([i,row['digest'],r['choices'],r['prices']])))
        if q not in goals:
            totals.update(overlap=1)
            continue
        if q in seen:
            totals.update(duplicate=1)
            continue
        seen.add(q)
        family=goals[q]
        options_by_form=defaultdict(list)
        for j,p in enumerate(r['proposals']):
            if 'form' not in p:continue
            key=bytes.fromhex(p['form'])
            prepared=pack(gen.decode(normalize(key)))
            require(key==prepared,'noncanonical policy write')
            lab=r['prices'][p['graph']]
            a,s=lab['area'],lab['slack']
            offer=p['offer']
            options_by_form[key].append((quality(a,s,width),j,[a,s,p['raw'][0],offer['fee'],
                       p['raw'][1],offer.get('draw',-1),'retrieve' in offer['roles'],
                       'sample' in offer['roles'],not offer['seen']]))
        choices=[(k,min(g)[2]) for k,g in options_by_form.items()]
        if len(choices)<2:
            totals.update(no_contrast=1)
            continue
        n=sum(x[1]>=0 for _,x in choices)
        sel='fit' if not family else 'diagnostic'
        totals.update({sel:1,sel+'_on_time':n,sel+'_programs':len(choices),
                       sel+'_some':int(0<n<len(choices)),sel+'_none':int(not n)})
        archive.append(dict(index=i,parent=row['digest'],q=q,fold=family,
                 context=signature(model.rules.modes,v,width),choices=choices))
    require(len(tags)==end and len(archive)==totals['fit']+totals['diagnostic'],'sampling')
    return archive,dict(rollouts=sha(raw(tags)),ledger=cfg,scope=partition,tally=dict(totals))


def save(path,meta,x):
    temp=path.with_suffix('.writing')
    with temp.open('wb') as f:
        np.savez_compressed(f,header=np.frombuffer(raw(meta),np.uint8),**x)
    os.replace(temp,path)
    return digest(path)


def load(path):
    with np.load(path,allow_pickle=False) as d:
        cfg=json.loads(d['header'].tobytes())
        require(cfg['engine']==code(),'example version')
        out={k:d[k] for k in d.files if k!='header'}
    return out,cfg


def prepare(a):
    t=cpu()
    boot()
    model=Decoder(a.net)
    book=read(a.book)
    bank=Bank(a.corpus,model)
    rows,info=examples(a.ledger,book,model,bank,a.end,a.replay)
    print('groups',info['tally'],cpu()-t,flush=True)
    keys={}
    tables=[]
    values=[]
    side=[]
    for j,r in enumerate(rows):
        side.append(r['context'])
        for k,(key,signals) in enumerate(r['choices']):
            nid=keys.setdefault(key,len(keys))
            tables.append([r['index'],j,r['fold'],r['q'],k,nid])
            values.append(signals)
    x=materialize(model.rules,keys)
    x.update(groups=np.asarray(tables,np.int32),values=np.asarray(values,np.float32),
            context=np.asarray(side,np.float32))
    goals=x['groups'][:,3]
    refs=x['groups'][:,5]
    require(np.all(x['mask'][refs]&goals==goals) and
         np.array_equal(gen.fee(x['info'])[refs],x['values'][:,3]),'illegal examples')
    cfg=dict(info,engine=code(),modes=model.header['modes'],programs=len(keys),
             semantics=sha(raw([k.hex() for k in keys])),end=a.end)
    h=save(a.out,cfg,x)
    y,d=load(a.out)
    require(d==cfg and all(np.array_equal(x[k],y[k]) for k in x),'round trip')
    print('archive',h,len(keys),len(tables),cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('book','net','corpus','ledger','out'):p.add_argument(name,type=Path)
    p.add_argument('--end',type=int,default=256)
    p.add_argument('--replay',action='store_true')
    prepare(p.parse_args())
