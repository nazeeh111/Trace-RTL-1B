"""Recompute all frozen mapped outcomes using data-only proof receipts.

No input RTL, generated netlists, free-form model output, prompts or solver
work directories are needed. This validates accounting and proof metadata.
Independently verify RTL by reconstructing inputs and repeating synthesis.
"""
from pathlib import Path
import sys
import gzip
import argparse
import json
import hashlib
import re
import copy
import collections

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
PANEL=REPO/'forge/evaluation'
sys.path.insert(0,str(PANEL))
from measure import report,read,hashed,require,PORTFOLIOS,stats

LOCK=read(PANEL/'freeze.json')
ARMS=sorted(LOCK['recipe']['plans'])
FILES=HERE/'receipts'


class MemoryPath:
    """Virtual read-only input for the same receipt verifier."""
    def __init__(self,data,path=''):
        self.data=data
        self.path=path
    def __truediv__(self,name):
        return MemoryPath(self.data,self.path+'/'+name if self.path else name)
    def __lt__(self,other):return self.path<other.path
    def exists(self):return self.path in self.data
    def read_bytes(self):return encode(self.data[self.path])
    def glob(self,pattern):
        require(not self.path and pattern=='session-*.json','only sessions')
        return [self/k for k in self.data if re.fullmatch(r'session-[a-zA-Z0-9_-]+\.json',k)]


def encode(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def roster(name):
    if name in ('cpu','parameters'):
        return read(HERE/('cpu-cases.json' if name=='cpu' else 'parameter-cases.json'))
    require(name=='public','unknown roster')
    items=read(REPO/'results/external.json')
    counts=collections.Counter()
    result=[]
    for instance in items:
        group=instance['group']
        counts[group]+=1
        prefix={'RTL-OPT':'rtlopt','yosys-simple':'simple'}[group]
        result.append(dict(id='%s-%03d'%(prefix,counts[group]),group=group,repository=group,
                           family=Path(instance['file']).stem,sha256=instance['sha256'],benchmark=False))
    require(counts=={'RTL-OPT':40,'yosys-simple':86},'wrong public collection')
    return result


def review(name,files):
    items=[]
    for case in roster(name):
        front=files[case['id']+'/front.json']['design']
        require(all(case.get(k,front[k])==front[k] for k in front) and
                all(case[k]==front[k] for k in ('id','group','family','repository','sha256','benchmark')),
                'different case identity')
        items.append(front)
    result=report(MemoryPath(files),items,LOCK,ARMS)
    rows=result['cases']
    for name_,row in result['totals']['methods'].items():
        if name_ in ARMS:
            require(row['best']['missing']==row['first']['missing']==0,'missing results')
    for row in rows:
        arms=row['arms']
        if row['eligible']:
            for k in ARMS:
                for choice in ('first','best'):
                    p=arms[k][choice]
                    require(p['area']>0 and p['slack']>=0 and p['gain']>=0,'invalid technology decision')
    return result


def keep(obj,keys):
    return {k:obj[k] for k in keys.split() if k in obj}


def proof(obj):
    q=keep(obj,'all_outputs_defined candidate canonical cpu eligible eqy eqy_cpu front_cpu mapping proof sat '
               'sat_cpu sim_cpu source spec timing_rescue top verified wall defined')
    if 'interface' in obj:q['interface']=hashed(obj['interface'])
    if 'simulation' in obj:q['simulation']=keep(obj['simulation'],'count digest exhaustive seed')
    for key in ('impl','original_impl','result_impl'):
        if key not in obj:continue
        imp=obj[key]
        q[key]=keep(imp,'area cec cec_cpu met sha slack sta_cpu synth_cpu')
        q[key]['constants']=hashed(imp['constants'])
    return q


def clean(row):
    item=keep(row,'accepted candidate cpu_before index method proposal_cpu proposal_wall request source status')
    # Validate the actual parameters with measure.report before compression.
    item['parameters']=row['parameters']
    if 'shared_verification' in row:item['shared_verification']=True
    if row.get('trace',{}).get('routing_stats') is not None:
        item['trace']=dict(routing_stats=keep(row['trace']['routing_stats'],'states'))
    if 'verification' in row:
        v=row['verification']
        check=keep(v,'accepted area candidate cpu eligible saved slack source verified wall')
        if row['accepted']:
            e=v['evidence']
            check['evidence']=dict(accepted=e['accepted'],check=proof(e['check']),independent=proof(e['independent']))
        item['verification']=check
    return item


def pack(name,root,source):
    cases=read(source)
    expected=report(root,cases,LOCK,ARMS)
    data={}
    for path in sorted(root.glob('session-*.json')):
        row=read(path)
        data[path.name]=keep(row,'arms budget contract development execution_cpu execution_wall frozen library '
                                  'models rss_kib setup_cpu tools')
    for row in expected['cases']:
        key=row['design']['id']
        folder=root/key
        def save(path,value):data[key+'/'+path]=value
        save('front.json',keep(read(folder/'front.json'),'design front_cpu request status reason'))
        for k in row['references']:
            path='references/'+k+'.json'
            ref=read(folder/path)
            r=keep(ref,'area contract cpu library mapping request slack source top valid verified wall reason')
            if ref['verified']:
                for c in ('first','second'):r[c]=proof(ref[c])
            save(path,r)
        for k in ARMS:
            path=k+'/result.json'
            save(path,keep(read(folder/path),'actual_verification_cpu best first method proposal_cpu request verification_cpu'))
            if row['eligible']:
                for j in range(1,len(LOCK['recipe']['plans'][k])+1):
                    path=k+f'/attempt-{j}.json'
                    save(path,clean(read(folder/path)))
    require(encode(expected)==encode(review(name,data)),'receipt changes results')
    # A fixed front-end rejection category includes the Verilog keyword.
    # Exclude only that complete literal from the source-text scan.
    raw=encode(data).replace(b'"ValueError one module required"',b'""')
    require(not any(k in raw for k in (b'/home/',b'/tmp/',b'ghp_',b'github_pat_',b'ssh-rsa ',b'BEGIN PRIVATE',
            b'file://',b'Authorization:',b'module ',b'assign ')),'unexpected source text or private path')
    return data


def compare(rows,method,stage='best'):
    pairs=[]
    for r in rows:
        a=r['arms'][method]
        b=r['arms']['best8']
        if not r['eligible'] or not b or not b['best']:continue
        x=a[stage]['area']
        y=b['best']['area']
        pairs.append((x,y))
    raw=[1.-x/y for x,y in pairs]
    return dict(n=len(rows),comparisons=len(raw),unresolved=len(rows)-len(raw),wins=sum(t>0 for t in raw),
                ties=raw.count(0.),losses=sum(t<0 for t in raw),signed=sum(raw)/len(rows),
                positive_only=sum(max(0.,t) for t in raw)/len(rows))


def groups(name,report):
    by=collections.defaultdict(list)
    for row in report['cases']:by[row['design']['group']].append(row)
    for group,rows in by.items():
        result=stats(rows,ARMS)
        comparisons={k:{stage:compare(rows,k,stage) for stage in ('first','best')} for k in ARMS}
        yield group,dict(metrics=result,versus_portfolio=comparisons,
                         issues=dict(collections.Counter(r['issue'] or 'supported' for r in rows)))


def tamper(data,result,name):
    selected=next(q for q in result['cases'] if q['arms']['trace']['best']['accepted'])
    path=selected['design']['id']+'/trace/'
    n=selected['arms']['trace']['best']['selected']
    k=path+'attempt-%d.json'%n
    for location,field,value in [('independent','sat',False),('independent','eqy',False),
            ('check','interface','changed'),('check','all_outputs_defined',False),
            ('independent','candidate','0'*64),('independent','result_impl',dict(area=0))]:
        trial=copy.deepcopy(data[k])
        trial['verification']['evidence'][location][field]=value
        try:review(name,{**data,k:trial})
        except (ValueError,KeyError):continue
        raise AssertionError('inconsistent proof accepted')


def main(a):
    dest=FILES/(a.name+'-mapped.json.gz')
    if a.build:
        data=pack(a.name,*a.build)
        tmp=dest.with_suffix('.partial')
        with tmp.open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g:
            g.write(encode(data))
        tmp.replace(dest)
    data=json.loads(gzip.decompress(dest.read_bytes()))
    final=review(a.name,data)
    if a.test:tamper(data,final,a.name)
    summary=dict(groups(a.name,final))
    table=dict(frozen=final['frozen'],stamp=final['stamp'],timing=final['timing'],groups=summary,
               gpu_seconds=0,receipt_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    if a.output:a.output.write_bytes(encode(table)+b'\n')
    print(a.name,len(data),table['receipt_sha256'],table['timing'])
    for group,r in summary.items():
        print(group,r['metrics']['n'],r['metrics']['eligible'])
        for key in ('trace','int8','off','shuffle','compact','fixed','editor','q25','q35'):
            row=r['metrics']['methods'][key]
            p=r['versus_portfolio'][key]['best']
            print(key,*(round(x*100,4) for x in (row['first']['mean'],row['best']['mean'],
                  p['signed'],p['positive_only'])),p['wins'],p['losses'],p['ties'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('public','parameters','cpu'))
    p.add_argument('--build',nargs=2,type=Path,metavar=('RESULTS','CASES'))
    p.add_argument('--test',action='store_true')
    p.add_argument('--output',type=Path)
    main(p.parse_args())
