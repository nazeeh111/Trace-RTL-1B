"""A second, fixed physical recipe for diagnosing implementation failures.

Use OpenROAD's native repair_design and repair_timing passes. Do not force
master swaps. Reserve one BUF_X1 per bit before looking at any rewrite.
This program never changes a frozen observation or ships predicted RTL.
"""
from pathlib import Path
import sys,os,argparse,tempfile,time,re
from buffered import (HERE,verify,environment,FILES,hashed,read,collect,
        digest,require,cpu,h,side,areas,inspect_source,experiment,MAPS,write,reason)
from physical import route

def brief(obj,folder):
    fields=dict(obj)
    err=fields.get('error','')
    if any(c in err for c in ['/',chr(92),'\n']):fields['error']='tool failure'
    if err and (folder/'route.log').is_file():
        text=(folder/'route.log').read_text(errors='replace')
        fields['tool_errors']=sorted(set(re.findall(r'\[ERROR ([A-Z]+-\d+)\]',text)))
    return fields

def twice(out,stamp,platform,size,dirs,name,tag,implementation,source,top,spec):
    require(len(dirs)==2 and dirs[0]!=dirs[1],'separate runs required')
    result=[];cost=0.
    for i,d in enumerate(dirs):
        check=read(d/'audit.json')
        key='original_impl' if name=='original' else 'result_impl'
        require(check['verified'] and check['spec']==spec and check['source']==source
                and check['top']==top and check[key]['sha']==implementation
                and h(d/(name+'_mapped.v'))==implementation and h(d/'spec.v')==spec,'wrong implementation')
        signature=hashed([stamp,source,top,spec,implementation,name,size,tag,i,FILES])
        dest=out/'implementations'/(signature+'.json')
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            saved=read(dest)
            require(saved['key']==signature and saved['digest']==hashed(saved['data']),'invalid checkpoint')
            r=saved['data']
        else:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                folder=Path(tmp)/'layout'
                r=brief(route(d,folder,platform,name,side=size,repair=True,targeted=False),folder)
            cost+=r['cpu']
            write(dest,dict(key=signature,digest=hashed(r),data=r))
        require(r['spec']==spec and r['source']==source and r['top']==top and r['input']==name
                and r['mapped']==implementation and r['side']==size and r['density']==.4
                and r['repair'] and not r['targeted'],'execution mismatch')
        result.append(dict(key=signature,record=r))
        print('route',top,tag[:9],i,r['verified'],r.get('area'),r.get('slack'),
              r.get('error',''),r.get('tool_errors',''),r['cpu'],flush=True)
    return result,cost

def run(args):
    seal=verify()
    cases=read(HERE/'cpu-cases.json')
    require(set(args.only)<={r['id'] for r in cases} and
            set(args.arms)<=set(seal['recipe']['plans']),'unregistered method or input')
    pinned=hashed([seal['identity'],environment()])
    stamp=hashed([pinned,h(__file__),h(HERE/'buffered.py')])
    for fname,sha in FILES.items():require(h(args.platform/fname)==sha,'routing file')
    for design in cases:
        key=design['id']
        if key not in args.only:continue
        top=design['top']
        folder=args.out/key
        folder.mkdir(exist_ok=True,parents=True)
        src=(args.inputs/design['file']).resolve()
        require(src.is_relative_to(args.inputs.resolve()),'input root')
        data=src.read_bytes()
        require(digest(data)==design['sha256'],'different input')
        row=collect(args.results,design,seal['recipe'],args.arms,pinned)
        require(row['eligible'],'no comparator')
        refs={m:read(args.results/key/'references'/(m+'.json')) for m in MAPS}
        base=refs['abc']
        bits=design['input_bits']+design['output_bits']
        buffer=areas()['BUF_X1']
        size=side(base['area'],bits,buffer)
        for method in args.arms:
            choice=row['arms'][method]['best']
            ticket=hashed([stamp,design,method,choice,size])
            dest=folder/(method+'.json')
            if dest.exists():
                require(read(dest)['request']==ticket,'different experiment')
                continue
            r=dict(recipe='native-repair',request=ticket,method=method,choice=choice,verified=False,
                   reason='no mapped gain',routes={},new_route_cpu=0.,saving=0.,execution=stamp,
                   design=row['design'],buffer=buffer,ports=bits,side=size,source_area=base['area'])
            t=cpu();w=time.monotonic()
            def pair(dirs,name,tag,impl,spec):
                receipts,new=twice(folder,stamp,args.platform,size,dirs,name,tag,impl,
                                   design['sha256'],top,spec)
                r['routes'][tag]=receipts
                r['new_route_cpu']+=new
                return receipts
            if choice['accepted']:
                candidate=(args.results/key/method/'result.v').read_bytes()
                require(digest(candidate)==choice['result'],'changed optimization')
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    try:
                        _,canon=inspect_source(data,top,Path(tmp)/'front',design['benchmark'])
                        experiment(Path(tmp),top,data,candidate,canon,choice,refs,base,r,pair)
                    except Exception as error:r.update(reason=reason(error),verified=False,saving=0.)
            r.update(cpu=cpu()-t,wall=time.monotonic()-w,gpu_seconds=0,
                     route_cpu=sum(q['record']['cpu'] for visited in r['routes'].values() for q in visited))
            write(dest,r)
            print('result',top,method,r['reason'],r['saving'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','results','platform','out'):p.add_argument(name,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--nangate45-2ns',action='store_true',required=True)
    run(p.parse_args())
