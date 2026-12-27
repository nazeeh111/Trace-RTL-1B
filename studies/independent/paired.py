"""Independently replay strict mapped wins and their two detailed routes.

Run this in one process per design. Only identical result RTL on that
design can reuse a route. Validation rechecks the recorded decision for
each method, including those with the same candidate reached separately.
"""
from pathlib import Path
from contextlib import nullcontext
import sys
import json
import argparse
import fcntl

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'forge'/'evaluation'))
from route_panel import run_case,environment,h,verify,FILES,MAPS,collect,require,read,hashed
from match import summary,original


def profile(alternate=False):
    parent=HERE/'plan.json'
    require(h(parent)=='3e6679c910c24a705fc5b4209de96d9a43803a03bd2e212a3454640d40796908','wrong plan')
    plans=read(parent)
    if alternate:
        import sensitivity
        plans=sensitivity.validated()
    lock=verify()
    lock['recipe']['plans']=plans
    lock['identity']='dev-'+hashed(plans)
    return lock,hashed([lock['identity'],environment()])


def safe_origin(source,row,base):
    key=row['id']
    entry=read(source/'ordered'/(key+'.json'))
    expected=hashed([row,read(HERE/'units.json')[key],h(HERE/'boundary.py'),h(HERE/'qualification.py')])
    require(entry['stamp']==expected and entry['id']==key,'ordered port proof changed')
    if not entry['valid']:return False
    check=entry['proof']
    require(check['defined'] and check['unconditional'] and
            set(check['evidence'])=={'ordered','defined','miter'},'source proof absent')
    if base.get('verified'):
        require(check['spec']==base['first']['spec']==base['second']['spec'],'ordered proof boundary')
    return True


def fallback(directory,row,source,stamp,arms):
    """Record the match.py original decisions without loading any proposer."""
    folder=directory/row['id']
    front=read(folder/'front.json')
    ref=read(folder/'references'/'abc.json')
    key=hashed([stamp,summary(row)])
    require(front['status']=='supported' and front['design']==summary(row)
            and front['request']==key and ref['request']==hashed([key,'abc'])
            and ref['source']==row['sha256'] and not ref['valid'],'reference status')
    raw=(source/row['file']).read_bytes()
    for name in arms:
        original(folder/name,hashed([key,name,ref['request']]),raw,name,
                 'reference failed equivalence or timing',True)
    print(row['id'],'return original',len(arms),flush=True)


def decisions(source,root,row,lock,arms,stamp):
    report=collect(root,row,lock['recipe'],arms,stamp)
    key=row['id']
    base=read(root/key/'references'/'abc.json')
    safe=safe_origin(source,row,base)
    portfolio=report['arms']['best8']['best']
    strict={}
    for name in arms:
        result=report['arms'][name]
        if not result:continue
        best=result['best']
        require(h(root/key/name/'result.v')==best['result'],'candidate or fallback changed')
        if safe and best['accepted'] and portfolio and best['area']<portfolio['area']:
            strict[name]=best
    return report,safe,strict


def identity(item):return (item['result'],item['area'],item['slack'])


def reused(folder,row,strict,stamp):
    """Index prior routed experiments by exact candidate, preserving failures."""
    done={}
    for arm,pick in strict.items():
        path=folder/row['id']/(arm+'.json')
        if not path.is_file():continue
        receipt=read(path)
        require(receipt['execution']==stamp and receipt['method']==arm and
                receipt['request']==hashed([stamp,row,arm,pick]) and receipt['choice']==pick,
                'stale experiment')
        signature=identity(pick)
        require(signature not in done,'duplicate experiment for identical RTL')
        done[signature]=arm
    return done


def layout(a,lock,stamp,row):
    arms=list(lock['recipe']['plans'])
    folder=a.out/row['id']
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        _,safe,strict=decisions(a.input,a.results,row,lock,arms,stamp)
        require(safe,'ordered input proof failed')
        done=reused(a.out,row,strict,stamp)
        order=(a.arms or ['path','classic','plan','fixed','compact','q25','q35','editor'])+arms
        for k in order:
            require(k in arms,'unregistered method')
            if k not in strict or identity(strict[k]) in done:continue
            run_case(a.results,row,lock,[k],stamp,a.input,a.out,a.platform)
            done=reused(a.out,row,strict,stamp)
            require(identity(strict[k]) in done,'missing receipt')
        print(row['id'],'strict',len(strict),'distinct',len(done),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('input','results'):p.add_argument(arg,type=Path)
    for arg in ('out','platform'):p.add_argument('--'+arg,type=Path)
    for arg in ('only','arms'):p.add_argument('--'+arg,nargs='+')
    for arg in ('fallback','sensitivity','nangate45-2ns'):p.add_argument('--'+arg,action='store_true')
    a=p.parse_args()
    lock,stamp=profile(a.sensitivity)
    require(a.nangate45_2ns and a.only,'specify cases and the fixed constraints')
    if not a.fallback:
        require(a.platform and a.out,'routing arguments')
        for name,expected in FILES.items():
            require(h(a.platform/name)==expected,'routing platform')
    cases=read(HERE/'cases.json')
    rows={row['id']:row for row in cases}
    require(set(a.only)<=set(rows) and len(a.only)==len(set(a.only)),'case list')
    context=nullcontext()
    if a.sensitivity:
        from aiger_adapter import using
        context=using()
    with context:
        for key in a.only:
            row=rows[key]
            require(h(a.input/row['file'])==row['sha256'],'different source')
            if a.fallback:
                fallback(a.results,row,a.input,stamp,list(lock['recipe']['plans']))
            else:
                layout(a,lock,stamp,row)


if __name__=='__main__':main()
