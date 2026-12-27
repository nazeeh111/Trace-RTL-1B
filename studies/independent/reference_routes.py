"""Post hoc check of sensitivity to selecting the reference before routing.

Replay every verified synthesis output. Keep this extra compute separate
from the registered comparison. A previously timed-out source is never
replaced. Receipt keys on original layouts match paired.py exactly.
"""
from pathlib import Path
import sys
from paired import profile,safe_origin,collect,require,h,read,hashed,FILES,MAPS,HERE
from route_panel import (inspect_source,reference,write,routed_pair,cpu,same_impl,
                         winner,compare,clean,route)
import argparse,json,time,tempfile,math,fcntl

AGREE=('top','source','spec','input','area','slack','side','density','repair','targeted',
       'mapped','routed.v','routed.def','extraction','tie_pins','reload_buffers','placement_slack')


def valid(rows):
    require(len(rows)==2,'route coverage')
    for v in rows:
        if not (v.get('verified') and v.get('cec') and v.get('meets') and not v.get('error')
                and v.get('violations')==v.get('electrical_violations')==0
                and 0<=v['slack']<=2 and v['area']>0):return False
    return all(rows[0][k]==rows[1][k] for k in AGREE) and rows[0].get('sizing_sha')==rows[1].get('sizing_sha')


def configuration(refs):
    base=refs['abc']
    require(base['valid'] and set(refs)==set(MAPS) and all(r['verified'] for r in refs.values()),'reference proof')
    side=max(64,8*math.ceil((math.sqrt(base['area']/.29)+6)/8))
    order=list(dict.fromkeys(['abc',winner(refs),*sorted(refs,key=lambda k:(not refs[k]['valid'],refs[k]['area'],k))]))
    first={}
    for method in order:
        item=refs[method]
        key=(item['second']['impl']['sha'],item['second']['spec'])
        first.setdefault(key,method)
    return side,{method:first[(r['second']['impl']['sha'],r['second']['spec'])] for method,r in refs.items()}


def arguments(case,stamp,r,side,tag):
    name='original'
    sig=r['second']['impl']['sha']
    return [[stamp,case['sha256'],case['top'],r['second']['spec'],sig,name,side,tag,j,FILES] for j in range(2)]


def saved(key,item):
    require(item['key']==hashed(key) and item['digest']==hashed(item['data']),'corrupt route record')
    _,source,top,spec,sig,name,side,*_=key
    d=item['data']
    require(d['source']==source and d['top']==top and d['spec']==spec and d['input']==name and
            d['mapped']==sig and d['side']==side and d['repair'] and d['reload_buffers'] and
            d['density']==.4 and d['targeted']=='guarded','different route request')
    return d


def run(a,lock,stamp,case):
    key=case['id']
    expected=collect(a.results,case,lock['recipe'],[],stamp)
    require(expected['eligible'] and expected['arms']['best8']['best'],'no fully measured comparison')
    refs={k:read(a.results/key/'references'/(k+'.json')) for k in MAPS}
    require(safe_origin(a.input,case,refs['abc']),'unsafe source')
    source=(a.input/case['file']).read_bytes()
    require(h(a.input/case['file'])==case['sha256'],'source changed')
    dest=a.out/key
    dest.mkdir(exist_ok=True,parents=True)
    primary=a.paired/key
    side,aliases=configuration(refs)
    top=case['top']
    for tag in dict.fromkeys(aliases.values()):
        if a.methods and tag not in a.methods:continue
        ref=refs[tag]
        request=arguments(case,stamp,ref,side,tag)
        cfg=hashed([case,ref['request'],request])
        with (dest/('.'+tag+'.lock')).open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            path=dest/(tag+'.json')
            if path.exists():
                row=read(path)
                require(row['config']==cfg,'different experiment')
            else:
                begin=time.monotonic()
                tick=cpu()
                reuse=all((primary/'implementations'/(hashed(q)+'.json')).is_file() for q in request)
                spent=0.
                # Save references to signed records rather than duplicating layouts.
                if not reuse:
                    with tempfile.TemporaryDirectory(dir=dest) as folder:
                        tmp=Path(folder)
                        _,canonical=inspect_source(source,top,tmp/'front',case['benchmark'])
                        result=reference(tmp/'ref',source,top,canonical,tag)
                        require(result['verified'] and result['valid']==ref['valid'],'remapping failure')
                        dirs=[]
                        for step in ('first','second'):
                            # The live frontend uses tuples for the pin contract.
                            # Compare the exact JSON encoding used by the checkpoint.
                            fresh=json.loads(json.dumps(result[step],allow_nan=False))
                            require(fresh['spec']==ref[step]['spec'],'different reference specification')
                            require(fresh['interface']==ref[step]['interface'],'different reference pins')
                            require(same_impl(fresh['impl'],ref[step]['impl']),'different reference map')
                            d=tmp/'ref'/step
                            write(d/'audit.json',dict(verified=True,source=case['sha256'],top=top,
                                spec=fresh['spec'],mapping=tag,original_impl=fresh['impl']))
                            dirs.append(d)
                        routes,spent=routed_pair(dest,stamp,a.platform,side,dirs,'original',tag,
                            ref['second']['impl']['sha'],case['sha256'],top,ref['second']['spec'])
                        require([e['key'] for e in routes]==list(map(hashed,request)),'different routes')
                row=dict(config=cfg,method=tag,reuse=reuse,keys=list(map(hashed,request)),new_route_cpu=spent,
                         call_cpu=cpu()-tick,call_wall=time.monotonic()-begin)
                write(path,row)
            require(row['keys']==list(map(hashed,request)) and row['method']==tag,'route order')
            store=primary if row['reuse'] else dest
            visits=[saved(q,read(store/'implementations'/(hashed(q)+'.json'))) for q in request]
            print(key,tag,row['reuse'],ref['valid'],valid(visits),visits[0].get('area'),visits[0].get('slack'),
                  round(row['call_cpu'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','results','paired','out','platform'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--methods',nargs='+',choices=tuple(MAPS))
    p.add_argument('--nangate45-2ns',action='store_true')
    a=p.parse_args()
    require(a.nangate45_2ns,'fixed timing contract required')
    for k,d in FILES.items():require(h(a.platform/k)==d,'platform')
    lock,stamp=profile()
    cases={case['id']:case for case in read(HERE/'cases.json')}
    for key in a.only:run(a,lock,stamp,cases[key])

