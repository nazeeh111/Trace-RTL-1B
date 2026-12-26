"""Rerun a fixed local proposal against the same two physical references.

This is a research receipt. It never returns an implementation. Reuse of
prior work requires matching the registered source, technology, netlist
and proof input separately for each of the two independent executions.
"""
import sys
from pathlib import Path
import math
import argparse
import tempfile
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'forge/evaluation'))
from route_panel import (verify,environment,h,hashed,collect,read,require,MAPS,experiment,
                         digest,cpu,write,FILES,inspect_source,reason,routed_pair)
from proof import CONTRACT


def evaluate(a):
    plan=verify()
    runtime=environment()
    stamp=hashed([plan['identity'],runtime])
    for key,val in FILES.items():require(h(a.platform/key)==val,'platform change')
    design,=[x for x in read(a.cases) if x['id']==a.design]
    root=a.out/a.design
    root.mkdir(exist_ok=True,parents=True)
    path=(a.inputs/design['file']).resolve()
    require(path.is_relative_to(a.inputs.resolve()),'nonlocal source')
    source=path.read_bytes()
    top=design['top']
    identity=digest(source)
    require(identity==design['sha256'],'case changed')
    row=collect(a.results,design,plan['recipe'],['trace'],stamp)
    require(row['eligible'],'ineligible source')
    refs={k:read(a.results/a.design/'references'/(k+'.json')) for k in MAPS}
    receipt=read(a.proposal/'report.json')
    raw=(a.proposal/'result.v').read_bytes()
    require(receipt['source']==identity and receipt['top']==top and receipt['result']==digest(raw)
            and receipt['accepted'] is True and receipt['best']['result']==digest(raw)
            and receipt['best']['accepted'] is True and receipt['best_of_eight'] is True
            and receipt['contract']==CONTRACT and receipt['benchmark']==design['benchmark']
            and receipt['tools']==runtime and receipt['frozen']==plan['identity'],'proposal changed')
    require(set(receipt['references'])==set(refs) and all(
        (receipt['references'][k][x]==v.get(x)) for k,v in refs.items() for x in ['area','slack','valid']),
        'comparator set changed')
    base=refs['abc']
    side=max(64,8*math.ceil((math.sqrt(base['area']/.29)+6)/8))
    info=receipt['best']
    report=dict(design=design,execution=stamp,choice=info,proposal=hashed(receipt),
                script=h(Path(__file__)),routes={},new_route_cpu=0.,verified=False,saving=0.,
                reason='incomplete',side=side,hardware_measurement=False)
    start=cpu()
    begin=time.monotonic()
    def pair(dirs,name,tag,implementation,spec):
        # No file in the earlier evaluation directory is modified.
        if a.cache and name=='original':
            for i in range(2):
                key=hashed([stamp,identity,top,spec,implementation,name,side,tag,i,FILES])
                file=a.cache/a.design/'implementations'/(key+'.json')
                if file.is_file():
                    data=read(file)
                    require(data['key']==key and data['digest']==hashed(data['data']),'cache integrity')
                    dest=root/'implementations'/file.name
                    dest.parent.mkdir(exist_ok=True)
                    if dest.is_file():require(read(dest)==data,'conflicting measurements')
                    else:write(dest,data)
        rows,used=routed_pair(root,stamp,a.platform,side,dirs,name,tag,implementation,identity,top,spec)
        report['routes'][tag]=rows
        report['new_route_cpu']+=used
        return rows
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        d=Path(tmp)
        try:
            _,canonical=inspect_source(source,top,d/'front',design['benchmark'])
            experiment(d,top,source,raw,canonical,info,refs,base,report,pair)
        except Exception as exc:
            report.update(reason=reason(exc),saving=0.,verified=False)
    report.update(cpu=cpu()-start,wall=time.monotonic()-begin,gpu_seconds=0,
                  route_cpu=sum(x['record']['cpu'] for rows in report['routes'].values() for x in rows))
    file=root/(digest(raw)+'.json')
    write(file,report)
    print(a.design,report['verified'],report['saving'],report['reason'],report['cpu'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['inputs','cases','results','proposal','platform','out']:p.add_argument(key,type=Path)
    p.add_argument('design')
    p.add_argument('--cache',type=Path)
    p.add_argument('--nangate45-2ns',action='store_true',required=True)
    evaluate(p.parse_args())
