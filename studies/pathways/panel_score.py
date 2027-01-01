"""Audit the exposed local diagnostic with a common unchanged fallback.

The same four-copy cost function applies to all generators. Each arm
sees at most three new implementation measurements. Keep the independently
measured seed on any failure, tie or regression. The seed is charged
separately from first attempts and is never removed from the denominator.
Only full 384-row receipts can be exported. Batch resampling is descriptive
and does not turn these old problems into an unseen processor benchmark.
"""
from collections import defaultdict,Counter
from contextlib import closing
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import json,gzip,sqlite3,zlib,sys,math,argparse,random,re,time,resource

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'forge'/'agent'))
from graph import Graph


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return sha256(b).hexdigest()
def check(x,msg):
    if not x:raise ValueError(msg)


def decode(path,q,profile=False):
    loc=path.resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(loc,uri=True)) as db:
        rows=db.execute('select stamp from settings').fetchall()
        check(len(rows)==1,'ambiguous settings')
        info=json.loads(rows[0][0])
        if not profile:check(info['development'] is True and not info.get('smoke') and
             not info.get('dry'),'not the development suite')
        data=[]
        source=[]
        for i in range(1024,1024+8*q,8):
            row=db.execute('select hash,payload from batches where i=?',(i,)).fetchone()
            check(row and sha(row[1])==row[0],'incomplete or corrupt batch '+str(i))
            fragment=json.loads(zlib.decompress(row[1]))
            check(len(fragment['rows'])==16,'partial batch')
            data.append(fragment)
            source.append(row[0])
    return info,source,data


def settings(a):
    return dict(hardware=sha(raw(a['hardware'])),source=sha(raw(a['source'])))


def make_corpus(pool,count=24):
    info,proof,batches=decode(pool,count,True)
    check(info['settings']==dict(seed=6703,slots=128,start=1024,step=8,steps=10,
                     stop=1216,take=16,width=64),'sample changed')
    examples=[t['profile'][:2] for batch in batches for t in batch['rows']]
    check(len({sha(raw(q)) for q in examples})==16*count,'duplicate profile')
    return dict(pool=sha(raw(info)),examples=examples)


def valid_key(h):return isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h)


@lru_cache(32768)
def reconstruct(n,gates,roots):
    # A pin in the low two positions varies per lane. Remaining pins
    # are shared. Preserve the two output positions until pruning, then
    # remove constants, positive direct ports and duplicate wires just
    # as in the measured local objective.
    g=Graph(8+n-2)
    shared=[2*k for k in range(9,g.n+1)]
    unique={}
    for pos in range(4):
        nodes=[4*pos+2,4*pos+4,*shared]
        for i,j,k in gates:
            a,b=nodes[i],nodes[j]
            nodes.append(g.XOR(a,b) if k==4 else g.AND(a^(k&1),b^(k>>1)))
        for r in roots:
            wire=(nodes[r//2] if r>=0 else 0)^(r&1)
            if wire>1 and (wire&1 or wire>>1>g.n):unique[wire]=True
    if not unique:return None
    g.out=list(unique)
    return sha(g.prune().binary())


@lru_cache(65536)
def check_program(x,y,gates,roots):
    # Separate from both the native solver and specification.Solution.
    n=len(x)
    check(3<=n<=10 and len(y)==4 and len(roots)==2 and len(gates)<=32,'domain')
    m=y[0]|y[1]|y[2]|y[3]
    check(m>0 and not m&(m+1) and m%15==0 and x[:2]==(10*(m//15),12*(m//15)) and
           all(0<=v<=m for v in (*x,*y)),'operand order')
    for j,(u,v,t) in enumerate(gates):
        check(all(type(z)==int for z in (u,v,t)) and 0<=u<v<n+j and 0<=t<=4,'unsound syntax')
    check(all(type(r)==int and -2<=r<2*(n+len(gates)) for r in roots),'unknown output')
    for s in range(m.bit_length()):
        bits=[(p>>s)&1 for p in x]
        for u,v,t in gates:
            bits.append(int(bits[u]!=bits[v]) if t==4 else
                  int(bits[u]==1-t%2 and bits[v]==1-t//2))
        pair=sum(((bits[r//2] if r>=0 else 0)^(r&1))<<k for k,r in enumerate(roots))
        check(y[pair]>>s&1,'invalid pair output')
    return reconstruct(n,gates,roots)


def parse(example,item,simple):
    if not simple:
        gates,roots=item['solution']
        g=check_program(*map(tuple,example),tuple(map(tuple,gates)),tuple(roots))
        check(item['graph']==g,'implementation differs')
    return item['graph']


def load(root,tag,corpus,count,simple=False):
    conf,proof,groups=decode(root/(tag+'.sqlite'),count)
    results=[]
    methods=None
    labels={}
    elapsed=[]
    timing=[]
    for bnum,batch in enumerate(groups):
        meter=batch['metrics']
        used=set()
        n=Counter()
        for j,src in enumerate(batch['rows']):
            example=corpus['examples'][16*bnum+j]
            check(src['key']==sha(raw(example)),'different sample')
            choices=src['choices']
            if methods is None:methods=sorted(choices)
            check(sorted(choices)==methods,'incomplete arm')
            out={}
            for method,submissions in choices.items():
                flags=src.get('generated',{}).get(method,[0]*len(submissions))
                check(len(submissions)<=3 and len(flags)==len(submissions),'submission limit')
                values=[]
                for item,origin in zip(submissions,flags,strict=True):
                    h=parse(example,item,simple)
                    check(origin in (0,1),'missing provenance')
                    if h is not None:
                        used.add(h)
                        area,slack,net=meter[h]
                        check(valid_key(h) and valid_key(net) and 0<area<1e5 and -100<slack<=2 and
                              labels.setdefault(h,meter[h])==meter[h],'bad map receipt')
                    values.append([h,int(origin),item['solution']])
                out[method]=values
                n[method]+=len(submissions)
            results.append(out)
        check(used==set(meter),'unreported measurement')
        charges={}
        for method in methods:
            v=batch['counts'][method]
            check(v['submitted']==n[method] and v['queries']==16 and v['charged']>=0,'cost')
            charges[method]=v
        elapsed.append(charges)
        timing.append(batch['implementation_cpu'])
    return dict(tag=tag,settings=settings(conf),config=sha(raw(conf)),batches=proof,
                 pool=corpus['pool'],records=results,metrics=labels,charges=elapsed,implementation=timing)


def verify(corpus,doc,count=24):
    check(doc['pool']==corpus['pool'] and len(doc['records'])==count*16 and
          len(doc['charges'])==len(doc['implementation'])==len(doc['batches'])==count and
          all(map(valid_key,doc['batches'])),'bad report')
    used=set()
    for idx,(q,items) in enumerate(zip(corpus['examples'],doc['records'],strict=True)):
        check(sorted(items)==sorted(doc['charges'][idx//16]),'missing arm')
        for options in items.values():
            check(len(options)<=3,'too many responses')
            for h,src,(gates,roots) in options:
                key=check_program(*map(tuple,q),tuple(map(tuple,gates)),tuple(roots))
                check(src in (0,1) and key==h,'different program')
                if h is not None:used.add(h)
    check(used==set(doc['metrics']),'unused implementation')
    for name,v in doc['metrics'].items():
        check(valid_key(name) and 0<v[0]<1e5 and -100<v[1]<=2 and valid_key(v[2]),'metric')
    for i,group in enumerate(doc['charges']):
        for key,m in group.items():
            check(m['queries']==16 and m['submitted']==sum(len(e[key]) for e in
                  doc['records'][i*16:(i+1)*16]) and math.isfinite(m['charged']) and m['charged']>=0,'bad cost')


def random_effect(values,groups=4096):
    check(values and len(values)%16==0,'block length')
    blocks=[sum(values[i:i+16])/16 for i in range(0,len(values),16)]
    n=len(blocks)
    rng=random.Random(18443)
    sample=sorted(sum(rng.choices(blocks,k=n))/n for _ in range(groups))
    return [round(q,6) for q in (sum(blocks)/n,sample[int(.025*groups)],sample[int(.975*groups)])]


def result(original,doc,name,limit):
    check(doc['settings']==original['settings'],'different corpus, tool or library')
    reused=doc['metrics'].keys()&original['metrics'].keys()
    check(all(doc['metrics'][h]==original['metrics'][h] for h in reused),'inconsistent common maps')
    def price(table,h):return table[h][:2] if h is not None else [0.,2.]
    gains=[]
    costs=Counter()
    stats=Counter()
    for j,(row,seed) in enumerate(zip(doc['records'],original['records'],strict=True)):
        if 'parent' in row:check(row['parent']==seed['parent'],'reference changed')
        baseline=seed['parent']
        check(len(baseline)<=1,'multiple fallbacks')
        candidates=row[name][:limit]
        stats.update(subjects=1,tried=len(candidates),missing=int(not candidates))
        points=[(*price(doc['metrics'],h),k,f,h) for k,(h,f,_) in enumerate(candidates)]
        stats['late']+=sum(int(v[1]<0) for v in points)
        stats['answered']+=int(any(v[1]>=0 for v in points))
        stats['forced']+=sum(v[3] for v in points)
        if not baseline:
            stats['no_reference']+=1
            gains.append(0.)
            continue
        h=baseline[0][0]
        area,slack=price(original['metrics'],h)
        if area<=0 or slack<0:
            stats['no_reference']+=1
            gains.append(0.)
            continue
        stats['active']+=1
        stats['reference_area']+=area
        keep=min([(area,slack,-1,0,h)]+[v for v in points if v[1]>=0],key=lambda v:(v[0],v[2]))
        gains.append(100*(area-keep[0])/area)
        stats.update(kept_area=keep[0],wins=int(keep[2]>=0),from_fork=keep[3],
                     forced_first=int(bool(points) and points[0][3]),slack=keep[1])
    for bank in doc['charges']:costs.update(bank[name])
    summary=dict(stats)
    summary.update(mean_gain=round(sum(gains)/len(gains),6),cpu=round(costs['charged'],6),
                 expanded=costs.get('expanded',0),proposals=costs.get('programs',0))
    return summary,gains


def emit(path,z):
    data=raw(z)+b'\n'
    blob=gzip.compress(data,compresslevel=6,mtime=0)
    if path.exists():check(gzip.decompress(path.read_bytes())==data,'different results')
    else:path.write_bytes(blob)
    return sha(data)


def read(path):return json.loads(gzip.decompress(path.read_bytes()))


def main(a):
    start=time.process_time()
    count=a.groups
    check(0<count<=24 and len(set(a.tag))==len(a.tag) and 'b269' in a.tag,'source')
    writing=a.export is not None
    if writing:
        check(count==24 and not a.simple and a.root is not None,'full receipts only')
        a.export.mkdir(exist_ok=True)
    if a.replay:
        check(not writing and count==24 and not a.simple and a.root is None,'replay mode')
        corpus=read(a.replay/'questions.json.gz')
    else:corpus=make_corpus(a.root/'forest/pool85.sqlite',count)
    if writing:print('questions',emit(a.export/'questions.json.gz',corpus))
    all_docs={}
    for tag in a.tag:
        check(re.fullmatch('[a-zA-Z0-9_]+',tag),'invalid label')
        if a.replay:
            v=read(a.replay/(tag+'.json.gz'))
            verify(corpus,v,count)
        else:v=load(a.root/'pathways',tag,corpus,count,a.simple)
        check(v['tag']==tag,'receipt label')
        if writing:
            verify(corpus,v,count)
            print('receipt',tag,emit(a.export/(tag+'.json.gz'),v),flush=True)
        all_docs[tag]=v
    result_book={}
    totals={}
    for tag,d in all_docs.items():
        for method in sorted(d['records'][0]):
            if method=='parent' and tag!='b269':continue
            key=tag+'/'+method
            if a.only and method not in a.only:continue
            records=[result(all_docs['b269'],d,method,h) for h in (1,3)]
            result_book[key]=records
            totals[key]=[k[0] for k in records]
            u,v=totals[key]
            print(key,*(x['mean_gain'] for x in (u,v)),u.get('wins',0),v.get('wins',0),
                 v.get('from_fork',0),v.get('late',0),round(v['cpu'],3))
    summary=dict(format=1,groups=count,observations=totals,
            mapping_cpu={k:sum(d['implementation']) for k,d in all_docs.items()})
    summary['paired']={}
    for x,y in (a.pair or []):
        a1=result_book[x]
        b1=result_book[y]
        tests=[]
        for i in (0,1):
            delta=[v-w for v,w in zip(a1[i][1],b1[i][1],strict=True)]
            tests.append(dict(blocks=random_effect(delta),positive=sum(d>1e-9 for d in delta),
                          negative=sum(d<-1e-9 for d in delta)))
        summary['paired'][x+' vs '+y]=tests
        print('paired',x,y,*[q['blocks'] for q in tests])
    if a.output:
        check(count==24 and not a.simple,'no export of partial results')
        print('summary',emit(a.output,summary))
    print('cost',round(time.process_time()-start,3),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--groups',type=int,default=24)
    p.add_argument('--tag',nargs='+',required=True)
    p.add_argument('--only',nargs='+')
    p.add_argument('--pair',nargs=2,action='append')
    for k in ('export','replay','output'):p.add_argument('--'+k,type=Path)
    p.add_argument('--simple',action='store_true')
    main(p.parse_args())

