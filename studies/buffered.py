"""Secondary experiment after insufficient placement capacity (GPL-0302).

Only the common die side changes. Include one BUF_X1 per interface bit
in the unoptimized source estimate, before consulting any rewrite.
Keep primary failures intact. Place all compared designs from scratch.
"""
from pathlib import Path
import argparse,sys,math,time,tempfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'forge/evaluation'))
from route_panel import (require,verify,environment,h,FILES,hashed,read,collect,cpu,
                        digest,MAPS,routed_pair,inspect_source,experiment,reason,write)
from collect import areas

def side(base,ports,buffer):
    return max(64,8*math.ceil((math.sqrt((base+ports*buffer)/.29)+6)/8))

def run(a):
    seal=verify()
    stamp=hashed([seal['identity'],environment()])
    for name,expected in FILES.items():require(h(a.platform/name)==expected,'platform')
    cases=read(HERE/'cpu-cases.json')
    require(set(a.only)<={x['id'] for x in cases},'case')
    for design in cases:
        key=design['id']
        if key not in a.only:continue
        top=design['top']
        src=(a.inputs/design['file']).resolve()
        require(src.is_relative_to(a.inputs.resolve()) and h(src)==design['sha256'],'input')
        source=src.read_bytes()
        row=collect(a.results,design,seal['recipe'],a.arms,stamp)
        require(row['eligible'],'unsupported baseline')
        refs={m:read(a.results/key/'references'/(m+'.json')) for m in MAPS}
        base=refs['abc']
        bits=design['input_bits']+design['output_bits']
        buffer=areas()['BUF_X1']
        size=side(base['area'],bits,buffer)
        spec=dict(mode='secondary',buffer=buffer,ports=bits,source_area=base['area'],
                  side=size,previous_side=side(base['area'],0,0),density=.4,code=h(__file__))
        require(size>spec['previous_side'],'no change in side')
        print('common floorplan',key,spec,flush=True)
        folder=a.out/key
        folder.mkdir(parents=True,exist_ok=True)
        for method in a.arms:
            pick=row['arms'][method]['best']
            request=hashed([stamp,design,method,pick,spec])
            target=folder/(method+'.json')
            if target.exists():
                require(read(target)['request']==request,'conflicting checkpoint')
                continue
            report=dict(design=row['design'],request=request,method=method,choice=pick,execution=stamp,
                        floorplan=spec,verified=False,saving=0.,reason='no mapped gain',routes={},new_route_cpu=0.)
            def pair(dirs,name,tag,implementation,metadata):
                rec,new=routed_pair(folder,stamp,a.platform,size,dirs,name,tag,implementation,design['sha256'],top,metadata)
                report['routes'][tag]=rec
                report['new_route_cpu']+=new
                return rec
            t=cpu();w=time.monotonic()
            if pick['accepted']:
                raw=(a.results/key/method/'result.v').read_bytes()
                require(digest(raw)==pick['result'],'output')
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    try:
                        _,known=inspect_source(source,top,Path(tmp)/'front',design['benchmark'])
                        experiment(Path(tmp),top,source,raw,known,pick,refs,base,report,pair)
                    except Exception as e:
                        report.update(reason=reason(e),verified=False,saving=0.)
            report.update(cpu=cpu()-t,wall=time.monotonic()-w,gpu_seconds=0,
                          route_cpu=sum(x['record']['cpu'] for v in report['routes'].values() for x in v))
            write(target,report)
            print(key,method,report['reason'],report['saving'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ('inputs','results','platform','out'):parser.add_argument(label,type=Path)
    parser.add_argument('--only',nargs='+',required=True)
    parser.add_argument('--arms',nargs='+',required=True)
    parser.add_argument('--nangate45-2ns',action='store_true',required=True)
    run(parser.parse_args())
