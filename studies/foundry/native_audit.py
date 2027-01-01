"""Audit the 16-parent experiment using the frozen, pre-aggregate rankings.

All 128 terminal records are necessary, including timing failures.
The originally specified diagnostic conditions on native feasibility.
Add a stricter column requiring source and proposal to meet the mapped
and native criteria. These one-route labels are not deployment approvals.
"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import sys,hashlib,json,gzip,zlib,sqlite3,math,random,argparse

HERE=Path(__file__).resolve().parent
ORDER=HERE/'results/foundry/grid100.json'
RECORD=HERE/'results/foundry/native16.json.gz'
PLAN='b8fe68c1bccb14f340cb77b2e14195bde39a39aa9390168cd7fd6e3fc52227bc'
FLOW='f0b70d254c2c51e591195f14aacd38e4bd4ddf3956fb16ae3db18d33c6007b49'
LIB='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'


def check(v,msg):
    if not v:raise ValueError(msg)


def sha(b):return hashlib.sha256(b).hexdigest()


def pack(d):return json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def identity(v):
    return type(v) is str and len(v)==64 and set(v)<=set('0123456789abcdef')


def order():
    b=ORDER.read_bytes()
    check(sha(b)==PLAN,'ranking changed')
    d=json.loads(b)
    check(len(d['predictions'])==35 and len(d['cohort'])==16 and
          Counter(row['role'] for row in d['cohort'])==Counter(fitting=12,diagnostic=4),'coverage')
    return d


def bundle(dbfile):
    d=order()
    c=sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        header=json.loads(c.execute('select config from header where idx=0').fetchone()[0])
        rows=[]
        for q in d['cohort']:
            values=[]
            for h in q['graphs']:
                blob=c.execute('select payload from vertices where parent=? and graph=? and trial=0',
                              (q['parent'],h)).fetchone()
                check(blob,'missing result')
                values.append(json.loads(zlib.decompress(blob[0])))
            rows.append(values)
        return dict(order=PLAN,header=header,rows=rows)
    finally:c.close()


def qualify(r,q,k):
    a,p=r['result_impl'],r['physical']
    check(r['verified'] and r['source']==q['graphs'][0] and r['graph']==q['graphs'][k]
          and r['proof']=='abc' and r['top']=='top' and a['cec'] and p['verified'] and p['cec']
          and p['repair'] and p['density']==.4 and p['targeted'] is False and p['side']==r['side']
          and p['mapped']==a['sha'] and p['input']=='candidate','different flow or graph')
    check(set(r['evidence'])=={'binary','candidatecec','candidate_mappedcec'} and
          all(map(identity,[r['spec'],r['candidate'],r['route_log'],*r['evidence'].values(),
             a['sha'],p['extraction'],p['routed.v'],p['routed.def'],p['routed.spef']])),
          'receipt missing')
    for e in (a,p):
        check(0<e['area']<1.e6 and -100<=e['slack']<=2 and math.isfinite(e['slack']),'price')
    check(0<r['cpu']<1.e5 and a['met']==(a['slack']>=0),'timing or cost')
    ok=(p['meets'] and p['violations']==0 and p['electrical_violations']==0 and
        not p.get('error') and 0<=p['slack']<=2)
    return a['area'],p['area'],a['met'],bool(ok)


def short(name):
    return name.split('-')[0]+'/'+name.split('/')[-1] if '/' in name else name


def interval(xs):
    # Paired resampling at the parent level. Pool model seeds first.
    rng=random.Random(787771)
    means=sorted(sum(rng.choices(xs,k=len(xs)))/len(xs) for k in range(10000))
    return [means[249],means[9749]]


def score(blob,replay=None):
    head=blob['header']
    check(blob['order']==PLAN and head['draw']==0 and head['version']==FLOW and
          head['platform']['library']==LIB,'input version')
    d=order()
    rows=d['cohort']
    metrics=[]
    totals=Counter()
    cells=set()
    for q,group in zip(rows,blob['rows'],strict=True):
        check(len(group)==8 and len(q['graphs'])==8 and
              len(set(r['side'] for r in group))==len(set(r['spec'] for r in group))==1,
              'floorplan or boundary')
        values=[qualify(r,q,k) for k,r in enumerate(group)]
        metrics.append(values)
        m=min(range(8),key=lambda i:values[i][0] if values[i][2] else math.inf)
        b=min(v[1] for v in values if v[3])
        totals.update(parents=1,strictly_different=int(not values[m][3] or values[m][1]>b))
        for rec,(_,_,ok1,ok2) in zip(group,values,strict=True):
            token=q['parent'],rec['graph']
            if token not in cells:
                totals.update(work_cpu=rec['cpu'],unique=1)
                cells.add(token)
            totals.update(candidates=1,met_map=int(ok1),met_route=int(ok2),
                          changed=int(ok1!=ok2),both=int(ok1 and ok2))
    views={}
    for kind in ('map','route','both'):
        for split in ('all','fitting','diagnostic'):
            scores=defaultdict(lambda:defaultdict(list))
            for name,pred in d['predictions'].items():
                label=short(name)
                archive=[]
                for j,(row,values,rank) in enumerate(zip(rows,metrics,pred['order'],strict=True)):
                    check(sorted(rank)==list(range(8)),'invalid order')
                    if split!='all' and row['role']!=split:continue
                    if kind=='map':
                        area=[v[0] for v in values]
                        valid=[v[2] for v in values]
                    else:
                        area=[v[1] for v in values]
                        valid=[v[3] and (kind=='route' or v[2]) for v in values]
                    def gain(k):
                        return max(0.,100.*(1-area[k]/area[0])) if valid[k] and valid[0] else 0.
                    top=rank[0]
                    first=gain(top)
                    three=max(map(gain,rank[:3]))
                    scores[label][j].append((first,three,float(not valid[top]),max(map(gain,rank))))
                    archive.append((top,first,three))
                if replay and kind in ('map','route'):
                    view={'all':'all','fitting':'mapped_fitting','diagnostic':'withheld'}[split]
                    proof=replay['results'][view][name]['rtl' if kind=='map' else 'route']
                    for idx,(top,first,three) in enumerate(archive):
                        check(top==proof['choice'][idx] and abs(first-proof['gains'][idx])<3e-5 and
                              abs(three-proof['best'][idx])<3e-5,'stored prediction replay')
            reduced={tag:{k:tuple(map(mean,zip(*t))) for k,t in each.items()}
                     for tag,each in scores.items()}
            aggregates={tag:list(map(mean,zip(*a.values()))) for tag,a in reduced.items()}
            contrasts={}
            origin=reduced['contrast/routed']
            for other in d['comparison'][1:]:
                contrasts[other]=[]
                for column in range(2):
                    xs=[z[column]-reduced[other][k][column] for k,z in origin.items()]
                    families=sorted({rows[k]['family'] for k in origin})
                    loo=[mean(x for k,x in zip(origin,xs) if rows[k]['family']!=f)
                         for f in families] if len(families)>1 else []
                    contrasts[other].append(dict(delta=mean(xs),win=sum(x>0.00001 for x in xs),
                         loss=sum(x<-.00001 for x in xs),bootstrap=interval(xs) if split=='all' else [],
                         missing_family=[min(loo),max(loo)] if loo else []))
            views[kind,split]=dict(scores=aggregates,contrasts=contrasts)
    return dict(totals=dict(totals),panels={k+'_'+v:d for (k,v),d in views.items()})


def run(a):
    blob=bundle(a.routes) if a.routes else json.loads(gzip.decompress(RECORD.read_bytes()))
    results=score(blob,json.loads(a.replay.read_bytes()) if a.replay else None)
    if a.save:
        check(a.routes and a.replay,'check against all fitted rankings before export')
        z=gzip.compress(pack(blob),mtime=0)
        if RECORD.exists():check(gzip.decompress(RECORD.read_bytes())==pack(blob),'changed export')
        else:RECORD.write_bytes(z)
    if a.output:a.output.write_bytes(json.dumps(results,sort_keys=True,indent=2).encode()+b'\n')
    print(results['totals'])
    for kind in ('route','both'):
        for split in ('all','diagnostic'):
            view=results['panels'][kind+'_'+split]
            for tag in order()['comparison']:
                print(kind,split,tag,*[round(x,4) for x in view['scores'][tag]])
    for tag,contrast in results['panels']['route_all']['contrasts'].items():
        print(tag,contrast)
    print('audit',sha(pack(blob)),sha(pack(results)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('routes','replay','output'):ap.add_argument('--'+k,type=Path)
    ap.add_argument('--save',action='store_true')
    run(ap.parse_args())

