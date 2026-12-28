"""Portable ledgers of the word-construction experiments.

Run without arguments to recompute every summary. With --compare, check
a fresh database against the archived decisions, formal results and
implementation numbers. Durations, allocation peaks and route log
hashes containing such measurements are excluded from comparisons.
"""
from pathlib import Path
import argparse,collections,gzip,hashlib,json,sqlite3,zlib

ROOT=Path(__file__).resolve().parent
CASES={
    'cubes/medium45':{'selection':190},
    'lanes/area45':{'train':1536,'selection':288},
    'lanes/pay45peek':{'selection':288},
    'lanes/grow45':{'wide':384},
}
EXCLUDED={'cpu','wall','duration','total','prediction','prepare','preparation',
           'measurement','construction','verification','proposal','peak_kib'}


def require(ok,why):
    if not ok:raise ValueError(why)


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(b):return hashlib.sha256(b).hexdigest()


def clean(x):
    if isinstance(x,list):return list(map(clean,x))
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items() if k not in EXCLUDED or not isinstance(v,(float,int))}
    return x


def snapshot(src,name):
    f=(src/name).with_suffix('.sqlite')
    d=sqlite3.connect(f.resolve().as_uri()+'?mode=ro',uri=True)
    header=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    rows=[]
    for key,part,i,b in d.execute('select parent,fold,idx,item from attempts order by fold,idx'):
        rows.append([key,part,i,json.loads(zlib.decompress(b))])
    d.close()
    return dict(header=header,name=name,rows=rows)


def values(v,header,q):
    prices=q.get('metrics',q.get('measurements',{}))
    arms=q.get('decisions',q.get('proposals'))
    out={}
    for label,z in arms.items():
        if 'result' in z:h,size=z['result']['hash'],z['result']['aig']
        elif 'graph' in z:h,size=z['graph'],z.get('score',z.get('size'))[0]
        else:h,size=z['hash'],z['cost'][0]
        require(len(h)==64 and size>=0,'missing graph')
        out[label]=(h,size,prices.get(h,{}))
    if prices:require(set(prices)=={a[0] for a in out.values()},'missing or surplus map')
    if 'actors' in header:require(set(arms)==set(header['actors']),'wrong arms')
    if v=='cubes/medium45':
        require(sha(raw({k:z['result'] for k,z in arms.items()}))==q['proposals'],'programs')
    elif v=='lanes/pay45peek':
        require(set(out)==set(header['methods']),'actor list')
        require(sha(raw([out[k][0] for k in header['methods']]))==q['sealed'],'proposal order')
    elif v=='lanes/grow45':
        require(sha(raw({k:z[0] for k,z in out.items()}))==q['sealed'],'proposals')
    return out


def verify(panel,show=True):
    name=panel['name']
    labels=CASES[name]
    base={'cubes/medium45':'binary','lanes/area45':'neutral','lanes/pay45peek':'neutral',
          'lanes/grow45':'neutral'}[name]
    index=collections.Counter()
    parents=set()
    totals=collections.defaultdict(collections.Counter)
    stats=collections.Counter()
    for key,part,i,q in panel['rows']:
        require(key not in parents and key==q.get('identity',q.get('parent')),'input identity')
        parents.add(key)
        require(index[part]==i,'input order')
        index[part]+=1
        z=values(name,panel['header'],q)
        stats.update(cases=1,cpu=q['cpu'],wall=q['wall'],actions=len(z),
                     maps=len(q.get('metrics',q.get('measurements',{}))))
        ref=z[base]
        for k,(h,size,obs) in z.items():
            r=totals[part,k]
            r.update(n=1,same=int(h==ref[0]),nodes=size,aig=100*(1.-size/max(1,ref[1])))
            good=obs.get('slack',-1)>=0 and obs.get('area',0)>0
            r.update(valid=int(good),area=obs['area'] if good else 0)
            m=ref[2]
            if good and m.get('slack',-1)>=0 and m.get('area',0)>0:
                change=100*(1.-obs['area']/m['area'])
                r.update(both=1,win=int(change>0),lose=int(change<0),signed=change,
                           keep=max(0,change),ties=int(change==0))
    require(dict(index)==labels,'sample counts '+str(dict(index)))
    if show:
        print(name,'vs',base,dict(stats))
        for (part,k),r in sorted(totals.items()):
            fields=[k,r['same'],r['nodes'],round(r['aig']/r['n'],3),r['valid'],r['both'],
                 r['win'],r['lose'],round(r['signed']/max(1,r['both']),3),
                 round(r['keep']/r['n'],3)]
            print(part,*fields)
    return totals


def main(a):
    for name in a.panels:
        folder,stem=name.split('/')
        f=ROOT/folder/'results'/(stem+'.json.gz')
        if a.export:
            require(not f.exists(),'will not overwrite '+str(f))
            d=snapshot(a.export,name)
            verify(d,False)
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(gzip.compress(raw(d),mtime=0))
        d=json.loads(gzip.decompress(f.read_bytes()))
        require(name==d['name'],'panel')
        verify(d,not a.quiet)
        if a.compare:
            fresh=snapshot(a.compare,name)
            verify(fresh,False)
            require(raw(clean(d))==raw(clean(fresh)),'receipt differs '+name)
        print(name,sha(f.read_bytes()),'OK')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--export',type=Path)
    g.add_argument('--compare',type=Path)
    p.add_argument('--quiet',action='store_true')
    p.add_argument('--panels',nargs='+',choices=list(CASES),default=list(CASES))
    main(p.parse_args())
