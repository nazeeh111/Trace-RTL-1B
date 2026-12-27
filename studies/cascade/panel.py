"""Audit proposal-time information and quantify generalization to new programs.

Only the directly remapped AIG estimate is scored here. These scores
cannot authorize RTL replacement. Every role gets zero savings for each
incomplete or failed intervention. Paired results retain all such zeros.
"""
from channels import load,raw,sha,Counter,Path,math,json,argparse,require
from interventions import db_open,zlib,stamp
from squares import mapped
import statistics,itertools


def fields(cfg):
    names=list(cfg['baselines'])
    n=dict(fixed=None)
    n.update({k:v['metadata']['kind'] for k,v in cfg['weights'].items()})
    for name,architecture in n.items():
        if architecture=='residual-code':names.append(name)
        else:names.extend(name+'.'+m for m in cfg['strategies'])
    require(len(set(names))==len(names),'duplicate role')
    return names


def get(d,book,part):
    cfg=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(cfg['manifest']==sha(raw(book)) and cfg['part']==part and cfg['toolchain']==stamp(),
           'benchmark mismatch')
    return cfg


def signed(data):
    require(data,'empty outcomes')
    groups={}
    for row,x in data:groups.setdefault(row['family'],[]).append(x)
    values={k:statistics.mean(g) for k,g in groups.items()}
    sums=[sum(v) for v in groups.values()]
    n=len(data)
    stat=abs(sum(sums))
    p=sum(abs(sum(s*t for s,t in zip(sign,sums)))+1.e-10>=stat
          for sign in itertools.product([-1.,1.],repeat=len(sums)))/(2**len(sums))
    return dict(difference=sum(sums)/n,families=values,signflip=p,wins=sum(x>1.e-9 for _,x in data),
                losses=sum(x< -1.e-9 for _,x in data),ties=sum(abs(x)<=1.e-9 for _,x in data))


def main(a):
    book=load(a.book)
    db=db_open(a.input)
    cfg=get(db,book,a.part)
    actors=fields(cfg)
    policies={k:[k] for k in actors}
    for group in a.sequence:
        k,v=group.split('=',1)
        programs=v.split(',')
        require(k not in policies and all(p in actors for p in programs) and
                len(set(programs))==len(programs),'invalid sequence')
        policies[k]=programs
    rows=book['parts'][a.part][:cfg['limit']]
    results={name:Counter() for name in policies}
    costs=Counter()
    events=[]
    for j,row in enumerate(rows):
        q=db.execute('select item from attempts where fold=? and idx=? and parent=?',
                (a.part,j,row['digest'])).fetchone()
        entry=dict(idx=j,family=row['family'],parent=row['digest'],decisions={})
        events.append(entry)
        if not q:
            costs['pending']+=1
            require(a.partial,'incomplete run')
            continue
        item=json.loads(zlib.decompress(q[0]))
        require(item['parent']==row['digest'],'misattribution')
        entry['payload']=sha(raw(item))
        costs.update(attempted=1,wall=item['wall'],cpu=item['cpu'])
        if 'failure' in item:
            costs['failed']+=1
            entry['failure']=item['failure']
            continue
        p=item['proposals']
        h=item['metrics']
        require(set(p)==set(actors) and row['hash']==item['source'],'proposal identity')
        require(sha(raw({k:x['info'] for k,x in p.items()}))==item['wiring'],'rewired')
        require(set(h)=={row['hash'],*(v['info']['digest'] for v in p.values())},'unmatched measurement')
        for v in h.values():
            if 'error' in v:continue
            require(0.<v['area']<1.e7 and -100.<v['slack']<=2. and len(v['net'])==64,
                   'invalid timing or area')
        costs.update(graphs=len(h),mapping=item['measure_cpu'],errors=sum('error' in m for m in h.values()))
        base=mapped(h[row['hash']])
        if base is None:
            costs['baseline_failed']+=1
            continue
        for key,names in policies.items():
            valid=[]
            z=results[key]
            z.update(baseline=base)
            for k in names:
                proposal=p[k]
                trace=proposal['trace']
                sig=proposal['info']['digest']
                area=mapped(h[sig])
                if area:valid.append((area, -h[sig]['slack'],k,sig))
                z.update(cpu=proposal['proposal'],evaluations=trace.get('calls',0),
                         starts=trace.get('starts',0),pairs=trace.get('pair',0),
                         strict=trace.get('both_up',0),macro=trace.get('macro',0))
                if '.' in k:require(1<=trace['calls']<=cfg['budget'],'decoder calls')
            if not valid:
                z['unavailable']+=1
                continue
            area,slack,actor,sig=min(valid)
            gain=max(0.,1.-area/base)
            entry['decisions'][key]=dict(candidate=actor,digest=sig,area=area,slack=-slack,
                        gain=gain,source=base,signed=1.-area/base)
            z.update(n=1,wins=int(area<base),losses=int(area>base),signed=1.-area/base,area=area,
                     returned=min(area,base),gains=gain)
    result={}
    for k,z in results.items():
        result[k]=dict(z,fallback=z['gains']/len(rows),raw_mean=z['signed']/max(1,z['n']))
    paired={}
    for comparison in a.compare:
        k,l=comparison.split(',')
        require(k in policies and l in policies,'unknown role')
        def gain(row,key):return row['decisions'].get(key,{}).get('gain',0.)
        paired[comparison]=signed([(e,gain(e,k)-gain(e,l)) for e in events])
    return dict(configuration=cfg,roles=policies,rows=len(rows),results=result,cost=costs,
                details=events,pairs=paired)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--part',choices=['selection','transfer'],default='selection')
    for k in ('sequence','compare'):p.add_argument('--'+k,nargs='*',default=[])
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    r=main(a)
    print('coverage',r['rows'],dict(r['cost']))
    for k,z in r['results'].items():
        print(k,z.get('n'),z.get('wins'),z.get('losses'),round(z['fallback']*100,4),
              round(z['raw_mean']*100,4),round(z.get('cpu',0.),4))
    for key,v in r['pairs'].items():print(key,v)
    if a.out:a.out.write_bytes(raw(r))

