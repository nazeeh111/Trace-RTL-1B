"""Report complete frozen transfer outcomes from the released receipts.

All-parent savings against the unmodified graph count unverified or
late pairs as zero. Raw paired savings retain regressions. The sign
test is descriptive since parents from a family need not be independent.
"""
from pathlib import Path
from collections import Counter
from statistics import mean,median
from hashlib import sha256
import json,gzip,math,itertools


HERE=Path(__file__).resolve().parent


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return sha256(x).hexdigest()


def require(x,msg):
    if not x:raise ValueError(msg)


def read(name):
    return json.loads(gzip.decompress((HERE/'results'/(name+'.json.gz')).read_bytes()))


def get(row,actor):
    h=row['origin'] if actor=='origin' else row['decisions'][actor]['result']['hash']
    return row.get('metrics',{}).get(h,{})


def good(v):return v.get('area',0)>0 and 0<=v.get('slack',-1)<=2 and bool(v.get('net'))


def contrast(rows,name,base):
    gain=[]
    wins=[]
    t=Counter()
    for row in rows:
        r,b,s=[get(row,key) for key in (name,base,'origin')]
        ok=good(r) and 'failure' not in row
        savings=100*(1-r['area']/s['area']) if ok and good(s) else 0.
        t.update(n=1,on_time=int(ok),positive=int(savings>0.),cpu=row['decisions'][name]['cpu'],
              measured=int('area' in r),source_valid=int(ok and good(s)))
        wins.append(max(0.,savings))
        if ok and good(b):
            gain.append(100*(1-r['area']/b['area']))
            t.update(area=r['area'],baseline=b['area'],slack=r['slack']-b['slack'])
    w=sum(v>0 for v in gain)
    l=sum(v<0 for v in gain)
    ties=len(gain)-w-l
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/(1<<(w+l)))
    return dict(t,pairs=len(gain),win=w,loss=l,tie=ties,hit_rate=w/max(1,len(gain)),
             sign_p=p,raw_mean=mean(gain) if gain else None,median=median(gain) if gain else None,
             min_saving=min(gain,default=None),max_saving=max(gain,default=None),
             slack_delta=t['slack']/len(gain) if gain else None,
             versus_source_with_fallback=mean(wins))


def results():
    book=read('manifest')
    payload=read('transfer')
    cfg=payload['settings']
    rows=payload['rows']
    require(raw(cfg)==(HERE/'transfer.json').read_bytes() and cfg['book']==sha(raw(book)),
            'mismatched registration')
    groups={}
    methods=list(rows[0]['decisions'])
    for row,item in zip(rows,book['parts']['transfer'],strict=True):
        require(row['digest']==item['digest'] and sorted(row['decisions'])==methods,'wrong parent')
        require(row['sealed']==sha(raw({k:v['result'] for k,v in row['decisions'].items()})),'changed graph')
        groups.setdefault(item['family'],[]).append(row)
    require(len(rows)==100 and len(groups)==3,'transfer coverage')
    checks={name:contrast(rows,name,'analytic32' if name.endswith('32') else 'analytic')
            for name in methods}
    small={k:contrast(v,*cfg['primary']) for k,v in groups.items()}
    t=Counter()
    for row in rows:
        t.update(cpu=row['cpu'],wall_sum=row['wall'],n=1,map_cpu=row.get('measurement',0),
                 graphs=row['candidates'],failure=int('failure' in row),
                 errors=sum('error' in x for x in row.get('metrics',{}).values()))
    extra={a+' vs '+b:contrast(rows,a,b) for a,b in [('future32','analytic'),
           ('future','immediate'),('future','init'),('future','shuffled'),('tail','future')]}
    return dict(families=small,comparison=checks,controls=extra,cost=dict(t),registration=sha(raw(cfg)))


if __name__=='__main__':
    print(json.dumps(results(),sort_keys=True,indent=2,allow_nan=False))
