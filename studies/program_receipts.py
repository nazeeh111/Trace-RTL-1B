"""Recompute the selected branch and switch comparisons without EDA.

All parents are synthetic. A second database for a screen is joined by
parent, split, row number and program digest. CPU and elapsed time are
retained in the public export but never compared on independent replay.
"""
from word_receipts import ROOT,require,raw,sha,snapshot,argparse,json,gzip,collections
import math

# Each screen records a single first attempt for every strategy.
CASES={
    'invent/target47':('arms',None,None,{'train':(0,1024),'selection':(0,192)}),
    'invent/interval48':('decisions',None,'fixed_1800',{'selection':(0,192)}),
    'tiles/outcomes48':('actions',None,None,{'train':(0,2048)}),
    'rails/on49':('item',None,'mux',{'train':(1024,1536)}),
    'weave/learners50':('programs','weave/actual50','catalogue',{'selection':(0,96)}),
    'weave/fresh50':('programs','weave/cost51','catalogue',{'selection':(96,224)}),
    'rotation/measure51':('plans',None,None,{'train':(0,1024)}),
}
TIMES={'cpu','total','measurement','nodes_cpu','wall','prep','proposal','proof','propose','equivalence',
       'compiled','replay','generated','elapsed','seconds','verification','peak_kib'}


def load(src,name):
    d=snapshot(src,name)
    screen=CASES[name][1]
    if screen:d['screen']=snapshot(src,screen)
    return d


def value(v):return type(v) in (float,int) and math.isfinite(v)


def stable(x):
    if isinstance(x,list):return [stable(t) for t in x]
    if not isinstance(x,dict):return x
    return {k:stable(v) for k,v in x.items() if k!='seal' and not (k in TIMES and value(v))}


def views(q,field):
    records=q[field]
    if field=='decisions':payload={k:v['graph'] for k,v in records.items()}
    else:payload=records
    require(sha(raw(payload))==q['seal'],'incorrect program digest')
    if field=='programs':
        require(all(len(t['attempts'])==1 for t in records.values()),'first only')
        return {k:t['attempts'][0] for k,t in records.items()}
    if field=='item':return records['actions']
    if field=='actions':return {str(j):t for j,t in enumerate(records)}
    return records


def eval_one(x,measured):
    h=x['graph']
    size=x['score'] if isinstance(x.get('score'),list) else x['size']
    require(len(h)==64 and type(size[0]) is int and size[0]>0,'missing size')
    v=measured[h]
    if 'error' in v:return size[0],None
    require(value(v['area']) and v['area']>0 and value(v['slack']) and
            -100.<v['slack']<=2. and len(v['net'])==64,'invalid metrics')
    return size[0],(v['area'] if v['slack']>=0 else None)


def review(d,show=False):
    name=d['name']
    field,extra,baseline,folds=CASES[name]
    needed=[(fold,j) for fold in sorted(folds) for j in range(*folds[fold])]
    require([(f,i) for k,f,i,x in d['rows']]==needed,'sample IDs')
    if extra:
        s=d['screen']
        require(s['name']==extra and s['header']['producer']==d['header'] and
                len(s['rows'])==len(needed),'wrong screen')
    counts=collections.Counter()
    seen=set()
    stats=collections.defaultdict(collections.Counter)
    stable_rows=[]
    for j,(k,part,i,q) in enumerate(d['rows']):
        require(k not in seen and q['parent']==k,'duplicate or wrong parent')
        seen.add(k)
        choices=views(q,field)
        row=q
        if extra:
            key,fold,num,row=s['rows'][j]
            require((key,fold,num)==(k,part,i) and row['source']==q['seal'] and row['parent']==k,'unbound cost')
            require(set(d['header']['methods'])==set(choices),'strategies')
        metrics=row.get('metrics',row.get('prices'))
        require(set(metrics)=={x['graph'] for x in choices.values()},'changed implementations')
        values={tag:eval_one(x,metrics) for tag,x in choices.items()}
        counts.update(parents=1,graphs=len(metrics),actions=len(choices),
            cpu=q['cpu']+(row['cpu'] if extra else 0.),
            failed=sum('error' in m for m in metrics.values()),
            negative=sum(m.get('slack',0)<0. for m in metrics.values()))
        stable_rows.append([k,part,i,stable(choices),metrics])
        if not baseline:continue
        size,ref=values[baseline]
        for method,(nodes,area) in values.items():
            z=stats[method]
            z.update(n=1,valid=int(area is not None),aig=100*(1-nodes/size),
                   same=int(choices[method]['graph']==choices[baseline]['graph']))
            if field=='programs':z.update(cpu=q[field][method]['cpu'])
            if ref is None or area is None:continue
            diff=100*(1.-area/ref)
            z.update(nboth=1,signed=diff,retained=max(0,diff),wins=int(diff>0),losses=int(diff<0))
    if show:
        print(name,dict(counts))
        for tag,z in sorted(stats.items()):
            print(tag,z['same'],z['valid'],z['nboth'],z['wins'],z['losses'],round(z['aig']/z['n'],3),
                  round(z['signed']/max(1,z['nboth']),3),round(z['retained']/z['n'],3),round(z['cpu'],3))
    return sha(raw([d['header'],stable_rows]))


def run(a):
    for name in a.panels:
        group,tag=name.split('/')
        dest=ROOT/group/'results'/(tag+'.json.gz')
        if a.export:
            data=load(a.export,name)
            review(data)
            body=raw(data)
            require(b'/home/' not in body and b'/tmp/' not in body,'paths in log')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():require(gzip.decompress(dest.read_bytes())==body,'refusing to overwrite a different file')
            else:dest.write_bytes(gzip.compress(body,compresslevel=6,mtime=0))
        result=json.loads(gzip.decompress(dest.read_bytes()))
        require(result['name']==name,'panel identity')
        fingerprint=review(result,not a.quiet)
        if a.compare:require(fingerprint==review(load(a.compare,name)),'decisions or costs changed')
        print(name,fingerprint,'OK',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for arg in ('compare','export'):a.add_argument('--'+arg,type=type(ROOT))
    a.add_argument('--panels',nargs='+',default=list(CASES),choices=tuple(CASES))
    a.add_argument('--quiet',action='store_true')
    run(a.parse_args())
