"""Audit observations on the previously opened CPU regions.

A receipt contains graph and mapped-netlist digests, metrics, timing,
costs, trial configurations and group identities. No RTL, netlists or
literal truth tables are distributed. The receipt checks accounting
and pairing. Recreate the experiments to repeat formal verification.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import re
import numpy as np


PANEL='9af19d2f0c9b135339cd6e2d7b83fc16af04b2e84842e2994c0d276584e02fa5'
TASKS='e1ff8934e8a08807a1c89606a6b98caeea071a24a9000d4c7282b025d3acc697'
SEAL='b9b0dbe07ad45f52e44e7f645b7282865f6135150057b9f9bf3770cdce5c809f'
MAPPER='b5d1396e3a5d19bf47301f4dfc94dd82019d5b2fdd58c22607060fa6890e162e'
INDEX='94d9caccb6aad848c07200f20bcb324fabfe40a3b39e7bea55ad08c2fccbf715'
PARENTS='2960fa1024039b40d7b4797991f4a895ee48c11b6a8278156fe6e2e4d9cd2807'
ROWS=1142


def check(ok,why):
    if not ok:raise ValueError(why)


def raw(o):
    return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(o):
    return hashlib.sha256(raw(o)).hexdigest()


def verify_name(h):
    check(isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h),'opaque id')


def collect(cases,runs):
    roster=json.loads(cases.read_bytes())
    check(digest(roster)==PANEL,'wrong roster')
    entries={}
    for item in runs:
        name,path=item.split('=',1)
        check(re.fullmatch('[a-z0-9]+',name) and name not in entries,'label')
        folder=Path(path)
        report=json.loads((folder/'report.json').read_bytes())
        entries[name]=dict(report=report,blocks=[json.loads(p.read_bytes()) for p in sorted(folder.glob('batch-*.json'))])
    return dict(parent={r['id']:r['repository'] for r in roster},runs=entries)


def reduce(record,meta):
    report=record['report']
    cfg=report['config']
    check((cfg['panel'],cfg['tasks'],cfg['mapper'],cfg['index'],cfg.get('frozen',cfg.get('frozen_parent')))==
          (PANEL,TASKS,MAPPER,INDEX,SEAL),'panel or mapper changed')
    check(report['gpu_seconds']==0,'unexpected GPU')
    methods=set(report['costs'])
    if 'steps' in cfg:
        check(methods==set(cfg['steps']),'incomplete methods')
        for k,v in cfg['steps'].items():
            prefix,stage=k.rsplit('-',1)
            check(prefix in cfg['arms'],'unregistered arm')
            if cfg['arms'][prefix]['mode']=='frontier':
                check(stage in ('beam1','beam4') and
                      v==dict(width=int(stage[-1]),extra=0,depth=7),'frontier budget')
            else:
                check(stage in ('direct','depth','retry','timed'),'unknown stage')
                check(v==dict(cap=32768,fan=1 if stage=='direct' else 6,
                               iterate=stage=='depth',micros=500 if stage=='timed' else 0),'budget')
    else:check(cfg['limit']==7 and cfg['widths']==[1,4] and len(methods)==24,'beam comparison')
    stats=defaultdict(Counter)
    total=defaultdict(Counter)
    case=defaultdict(lambda:defaultdict(Counter))
    anchors=[]
    results=[]
    costs=Counter()
    for b in record['blocks']:
        if 'algorithm' in cfg:
            check(digest({k:v for k,v in b.items() if k!='digest'})==b['digest'],'chunk digest')
        check(b['key']==digest(cfg) and b['offset']==len(anchors) and 0<len(b['cases'])<=48,'chunk')
        check(len(b['metrics'])==b['networks'] and set(b['costs'])==methods,'missing cost')
        for k,row in b['costs'].items():
            check(row['cpu']>=0 and all(math.isfinite(x) and x>=0 for x in row.values()),'invalid charge')
            stats[k].update(row)
        check(b['cpu']>=b['mapping_cpu']>=0 and b['wall']>=0 and
              b['cpu']+1.e-5>=b['mapping_cpu']+sum(c['cpu'] for c in b['costs'].values()),'chunk costs')
        costs.update(all_batches=b['cpu'],mapping_cpu=b['mapping_cpu'],networks=b['networks'],wall=b['wall'])
        used=set()
        for h,(area,s,proof) in b['metrics'].items():
            verify_name(h);verify_name(proof)
            check(area>0 and math.isfinite(area) and s>=0 and math.isfinite(s),'untimed graph')
        for row in b['cases']:
            i=row['case']
            base=row['source']
            used.add(base)
            a,s,h=b['metrics'][base]
            check(i in meta and set(row['programs'])==methods,'missing attempt')
            anchors.append(({k:v for k,v in row.items() if k!='programs'},a,s,h))
            obs={}
            for k,(tag,solved) in row['programs'].items():
                used.add(tag)
                v,t,u=b['metrics'][tag]
                check(type(solved) is bool and (solved or tag==base),'bad fallback')
                saved=max(0.,a-v)
                for ctr in (total[k],case[i][k]):
                    ctr.update(before=a,after=v,solved=int(solved),wins=int(saved>0),larger=int(v>a),
                               untimed=0,saved=saved,n=1)
                obs[k]=(int(solved),saved,a-v,tag)
            results.append(obs)
        check(used==set(b['metrics']),'unattached costs')
    check(len(anchors)==ROWS and len(case)==22 and set(case)==set(report['by_case']),'partial roster')
    for d in [total,*case.values()]:
        for z in d.values():
            z.update(dict(gain=z['saved']/z['before'],raw_gain=1.-z['after']/z['before']))
    check(report['totals']==total and report['by_case']==case and stats==report['costs'],'totals')
    check(report['networks']==costs['networks'],'unique mapping count')
    for k,field in (('mapping_cpu','mapping_cpu'),('all_batches','cpu')):
        # The original report sums floats with the interpreter's built-in
        # sum. Allow one nanosecond for differences across Python versions.
        costs[k]=sum(b[field] for b in record['blocks'])
        check(math.isclose(report[k],costs[k],rel_tol=0.,abs_tol=1.e-9),'timing ledger')
    return anchors,results,dict(costs)


def interval(values):
    return np.quantile(values,[.025,.975],axis=0).tolist()


def compare(anchors,results,parents,methods,ref,repetitions=20000):
    clusters=sorted(set(parents.values()))
    index={s:j for j,s in enumerate(clusters)}
    lookup={k:j for j,k in enumerate(methods)}
    cells=np.zeros((len(clusters),len(methods),3))
    area=np.zeros(len(clusters))
    count=np.zeros(len(clusters))
    for (row,a,_,_),r in zip(anchors,results,strict=True):
        i=index[parents[row['case']]]
        count[i]+=1
        area[i]+=a
        cells[i]+=np.asarray([r[k][:3] for k in methods])
    weights=np.random.default_rng(812).multinomial(len(clusters),[1/len(clusters)]*len(clusters),size=repetitions)
    weights=weights[weights@area>0]
    def rates(matrix,k):
        denom=np.stack((matrix@count,matrix@area,matrix@area),1)
        return np.divide(matrix@cells[:,lookup[k]],denom,out=np.zeros_like(denom),where=denom>0)
    drop=np.ones((len(clusters),len(clusters)))-np.eye(len(clusters))
    obs=np.ones((1,len(clusters)))
    out={}
    z=rates(weights,ref)
    for k in methods:
        values=rates(weights,k)
        delta=values-z
        leave=rates(drop,k)-rates(drop,ref)
        out[k]=dict(estimate=rates(obs,k)[0].tolist(),ci=interval(values),
            difference=(rates(obs,k)-rates(obs,ref))[0].tolist(),difference_ci=interval(delta),
            drop_range=[leave.min(0).tolist(),leave.max(0).tolist()],
            distinct=sum(r[k][3]!=r[ref][3] for r in results))
    return dict(seed=812,clusters=dict(zip(clusters,count.astype(int).tolist())),reference=ref,
          metrics=['completion','saved','raw'],replicates=len(weights),requested=repetitions,methods=out)


def audit(data,reference,repetitions=20000):
    parents=data['parent']
    check(digest(parents)==PARENTS,'repository assignment changed')
    base=None
    all_rows=[{} for _ in range(ROWS)]
    prices={}
    combined={}
    for label,entry in data['runs'].items():
        anchors,results,costs=reduce(entry,parents)
        report=entry['report']
        cfg=report['config']
        frozen=(anchors,cfg['tools'],cfg['sta'],report['regions'],report['unsupported'])
        if base is None:base=frozen
        check(base==frozen,'mismatched observable, source, timing, tool or exclusion')
        prices[label]=costs
        for combined_row,row in zip(all_rows,results,strict=True):
            combined_row.update({label+'/'+k:value for k,value in row.items()})
        for k,v in report['totals'].items():
            combined[label+'/'+k]=dict(**v,proposal_cpu=report['costs'][k]['cpu'])
    check(reference in combined,'reference')
    comparison=compare(anchors,all_rows,parents,sorted(combined),reference,repetitions)
    return dict(cases=len(parents),rows=ROWS,totals=combined,costs=prices,comparison=comparison)


def tamper(data,reference):
    # Re-run accounting after a hypothetical edit and rehash. This checks
    # invariants beyond the gzip and enclosing digest.
    parents=data['parent']
    key=next(iter(parents))
    original=parents[key]
    parents[key]=next(v for v in parents.values() if v!=original)
    try:audit(data,reference,32)
    except ValueError as err:check(str(err)=='repository assignment changed','unexpected error')
    else:raise AssertionError('reassigned repository')
    finally:parents[key]=original
    for entry in data['runs'].values():
        b=entry['blocks'][0]
        total=next(iter(entry['report']['totals'].values()))
        row=b['cases'][0]
        key=next(iter(row['programs']))
        charges=b['costs'][key]
        for dest,field,value in ((total,'wins',total['wins']+1),(charges,'cpu',-1.),
                (row['programs'],key,[row['source'],3]),(b,'offset',1),
                (b['metrics'],row['source'],[1,-.001,'0'*64])):
            old=dest[field]
            dest[field]=value
            before=b.pop('digest',None)
            if before:b['digest']=digest(b)
            try:reduce(entry,parents)
            except ValueError:pass
            else:raise AssertionError('tampered '+str(field))
            finally:
                dest[field]=old
                if before:b['digest']=before
    print('rejected',1+5*len(data['runs']),'inconsistent records')


def run(a):
    if a.build:
        check(a.panel and a.runs,'missing sources')
        data=collect(a.panel,a.runs)
        record=dict(data=data,digest=digest(data))
    else:
        record=json.loads(gzip.decompress(a.receipt.read_bytes()))
        data=record['data']
        check(record['digest']==digest(data),'receipt integrity')
    view=audit(data,a.reference)
    if a.test:tamper(data,a.reference)
    if a.build:
        a.receipt.write_bytes(gzip.compress(raw(record),compresslevel=6,mtime=0))
    if a.out:a.out.write_bytes(raw(view)+b'\n')
    print(view['comparison']['clusters'])
    for k,v in sorted(view['totals'].items()):
        if not a.filter or re.search(a.filter,k):
            test=view['comparison']['methods'][k]
            lo,hi=test['difference_ci']
            print(k,v['solved'],v['wins'],v['larger'],*[round(100*v[x],4) for x in ('gain','raw_gain')],
               round(v['proposal_cpu'],4),round(100*lo[1],4),round(100*hi[1],4),
               [round(100*x[1],4) for x in test['drop_range']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    p.add_argument('runs',nargs='*')
    p.add_argument('--build',action='store_true')
    p.add_argument('--panel',type=Path)
    p.add_argument('--test',action='store_true')
    p.add_argument('--reference',default='writer/exact-direct')
    p.add_argument('--filter')
    p.add_argument('--out',type=Path)
    run(p.parse_args())
