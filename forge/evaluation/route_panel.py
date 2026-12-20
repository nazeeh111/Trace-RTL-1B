"""Double route selected implementations of a sealed panel without retuning.

Only separate implementations with exactly matching inputs may share a
receipt, and the two replay indices always have disjoint executions. This
script produces research receipts. Use local.py for RTL delivery.
"""
from pathlib import Path
import argparse,json,tempfile,time,math,re
from lock import verify,environment,h
from measure import read,hashed,collect,require
from proof import inspect_source,certify,reference,reason,write,digest,same_impl,cpu,MAPS
from physical_comparison import winner
from physical import route,consistent,FILES

def clean(row):
    if 'error' in row and any(x in row['error'] for x in ('/',chr(92),'\n')):
        row=dict(row,error='tool or artifact error')
    return row

def routed_pair(out,execution,platform,side,dirs,name,tag,implementation,source,top,spec,*,run=route):
    seq=[];new_cpu=0.
    require(len(dirs)==2 and dirs[0]!=dirs[1],'independent replay folders')
    for j,src in enumerate(dirs):
        check=read(src/'audit.json')
        kind='original_impl' if name=='original' else 'result_impl'
        require(check['verified'] and check['source']==source and check['top']==top and check['spec']==spec
                and check[kind]['sha']==implementation and h(src/(name+'_mapped.v'))==implementation
                and h(src/'spec.v')==spec,'different routing input')
        key=hashed([execution,source,top,spec,implementation,name,side,tag,j,FILES])
        p=out/'implementations'/(key+'.json')
        if p.exists():
            memo=read(p)
            require(memo['key']==key and memo['digest']==hashed(memo['data']),'receipt mismatch')
            item=memo['data']
        else:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                item=clean(run(src,Path(tmp)/'layout',platform,name,side=side,repair=True,targeted='guarded'))
            new_cpu+=item['cpu']
            p.parent.mkdir(exist_ok=True)
            write(p,dict(key=key,digest=hashed(item),data=item))
        require(item['top']==top and item['source']==source and item['spec']==spec and item['input']==name
                and item['mapped']==implementation and item['side']==side and item['density']==.4 and
                item['targeted']=='guarded' and item['repair'],'incorrect route request')
        seq.append(dict(key=key,record=item))
        print('route',top,name,tag[:10],j+1,item['verified'],item.get('area'),item.get('slack'),
              item.get('error',''),item['cpu'],flush=True)
    return seq,new_cpu

def compare(a,b):
    pairs=[dict(original=x['record'],candidate=y['record']) for x,y in zip(a,b,strict=True)]
    require(len(pairs)==2,'expected two routes')
    ok=consistent(*pairs)
    return dict(verified=ok,saving=(1.-b[-1]['record']['area']/a[-1]['record']['area']) if ok else 0.)

def experiment(folder,top,source,raw,canonical,info,refs,base,report,pair):
    identity=digest(source)
    require(digest(raw)==info['result'] and identity==base['source'],'unbound RTL')
    fresh=certify(folder,source,raw,top,canonical=canonical)
    report['verification']=fresh
    require(fresh['accepted'],'mapped recheck')
    a,b=fresh['check'],fresh['independent']
    require(same_impl(a['original_impl'],base['second']['impl']) and
            (b['result_impl']['area'],b['result_impl']['slack'])==(info['area'],info['slack']),
            'source or area changed')
    dirs=[folder/'check',folder/'replay']
    abc=pair(dirs,'original','abc',a['original_impl']['sha'],a['spec'])
    candidate=pair(dirs,'candidate',info['result'],a['result_impl']['sha'],a['spec'])
    report.update(default=compare(abc,candidate))
    best=winner(refs)
    report['comparator']=best
    if info['area']>=refs[best]['area']:
        report['reason']='no mapped gain against portfolio'
        return
    strong=abc
    if best!='abc':
        path=folder/'strong'
        mapped=reference(path,source,top,canonical,best)
        report['reference']=mapped
        require(mapped['valid'] and same_impl(mapped['second']['impl'],refs[best]['second']['impl'])
                and mapped['second']['spec']==a['spec'],'changed stronger reference')
        sides=[]
        for part in ('first','second'):
            row=mapped[part]
            write(path/part/'audit.json',dict(verified=mapped['verified'],source=identity,top=top,
                             spec=row['spec'],mapping=best,original_impl=row['impl']))
            sides.append(path/part)
        strong=pair(sides,'original',best,mapped['second']['impl']['sha'],a['spec'])
    portfolio=compare(strong,candidate)
    ok=portfolio['verified'] and report['default']['verified']
    report.update(portfolio=portfolio,verified=ok,saving=portfolio['saving'] if ok else 0.,
                  reason='verified' if ok else 'routed win unverified')


def run_case(root,design,lock,methods,stamp,source_dir,out,platform):
    key=design['id']
    row=collect(root,design,lock['recipe'],methods,stamp)
    d=out/key
    d.mkdir(parents=True,exist_ok=True)
    src=(source_dir/design['file']).resolve()
    require(src.is_relative_to(source_dir.resolve()),'nonlocal input')
    source=src.read_bytes()
    require(digest(source)==design['sha256'],'source changed')
    refs={k:read(root/key/'references'/(k+'.json')) for k in MAPS} if row['eligible'] else {}
    top=design['top']
    for k in methods:
        item=row['arms'][k]
        require(item is not None,'missing search outcome '+key+' '+k)
        chosen=item['best']
        request=hashed([stamp,design,k,chosen])
        dest=d/(k+'.json')
        if dest.exists():
            require(read(dest)['request']==request,'route checkpoint mismatch')
            continue
        report=dict(design=row['design'],request=request,method=k,choice=chosen,execution=stamp,
            verified=False,saving=0.,reason='no verified mapped win',routes={},new_route_cpu=0.)
        t=cpu();w=time.monotonic()
        if chosen['accepted']:
            raw=(root/key/k/'result.v').read_bytes()
            require(digest(raw)==chosen['result'],'changed candidate')
            base=refs['abc']
            side=max(64,8*math.ceil((math.sqrt(base['area']/.29)+6)/8))
            def pair(dirs,name,tag,implementation,spec):
                receipts,new=routed_pair(d,stamp,platform,side,dirs,name,tag,implementation,design['sha256'],top,spec)
                report['routes'][tag]=receipts
                report['new_route_cpu']+=new
                return receipts
            with tempfile.TemporaryDirectory(dir=d) as tmp:
                folder=Path(tmp)
                try:
                    _,canonical=inspect_source(source,top,folder/'front',design['benchmark'])
                    experiment(folder,top,source,raw,canonical,chosen,refs,base,report,pair)
                except Exception as e:
                    report.update(reason=reason(e),verified=False,saving=0.)
        report.update(cpu=round(cpu()-t,6),wall=round(time.monotonic()-w,6),
            route_cpu=sum(r['record']['cpu'] for seq in report['routes'].values() for r in seq),gpu_seconds=0)
        write(dest,report)
        print('result',key,k,report['verified'],report['saving'],report['reason'],report['cpu'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('input','cases','results','platform','out'):p.add_argument(key,type=Path)
    p.add_argument('--only',nargs='+')
    p.add_argument('--arms',nargs='+',default=['trace','int8'])
    p.add_argument('--nangate45-2ns',action='store_true',required=True)
    args=p.parse_args()
    snapshot=verify()
    require(set(args.arms)<=set(snapshot['recipe']['plans']),'unregistered method')
    stamp=hashed([snapshot['identity'],environment()])
    cases=read(args.cases)
    ids={x['id'] for x in cases}
    require(len(ids)==len(cases) and set(args.only or [])<=ids,'design list')
    for name,expected in FILES.items():
        require(h(args.platform/name)==expected,'routing platform')
    for item in cases:
        if args.only and item['id'] not in args.only:continue
        run_case(args.results,item,snapshot,args.arms,stamp,args.input,args.out,args.platform)

if __name__=='__main__':main()

