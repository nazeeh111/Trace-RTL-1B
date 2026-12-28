"""Audit adverse first steps without dropping failed or tied comparisons.

These are *retrospective training* rows. The prefix is a decision to add
a gate in the backward constructor, followed by the normal completion
solver. A different prefix re-solves that suffix from scratch.
"""
from pathlib import Path
import json,sqlite3,collections,gzip,hashlib,zlib,argparse

ROOT=Path(__file__).resolve().parent
COUNT=1260


def check(condition,message):
    if not condition:raise ValueError(message)


def raw(q):return json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):return hashlib.sha256(x).hexdigest()


def collect(source,indices):
    out={}
    for key,f in [('trace','hist50'),('edits','orders50'),('physical','paid50')]:
        d=sqlite3.connect((source/'weave'/(f+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True)
        header=json.loads(d.execute('select config from header').fetchone()[0])
        rows=[]
        if key=='physical':
            for parent,g,j,b in d.execute('select parent,graph,trial,payload from vertices'):
                q=json.loads(zlib.decompress(b))
                if q['index'] not in indices:continue
                check(q['graph']==g and q['trial']==j,'receipt key')
                rows.append([q['index'],parent,q])
            rows.sort(key=lambda x:(x[0],x[2]['trial'],x[2]['slot']))
        else:
            for i,parent,b in d.execute("select idx,parent,item from attempts where fold='train' and idx<? order by idx",(COUNT,)):
                rows.append([i,parent,json.loads(zlib.decompress(b))])
        out[key]=dict(header=header,rows=rows)
        d.close()
    return dict(indices=sorted(indices),**out)


def area(v):
    if v and v.get('slack',-1)>=0 and v.get('area',0)>0:return v['area']


def physical(v):
    q=v.get('physical',{})
    m=v.get('result_impl',{})
    if not (v['verified'] and q.get('verified') and q.get('cec') and q.get('meets')
            and q.get('electrical_violations')==q.get('violations')==0 and q.get('extraction')
            and not q.get('error') and m.get('met') and m.get('cec') and m.get('sha')==q.get('mapped')):
        return
    return area(q)


def review(d,show=True):
    traces,edits,receipts=[d[k]['rows'] for k in ('trace','edits','physical')]
    check(d['physical']['header']['form']==d['edits']['header'] and
          d['edits']['header']['source']==d['trace']['header'],'configuration')
    book=json.loads(gzip.decompress((ROOT/'invent/parents46.json.gz').read_bytes()))['parts']['train']
    check([i for i,h,q in traces]==list(range(COUNT)),'missing training parent')
    stats=collections.Counter()
    wanted=[]
    for i,h,q in traces:
        z=q['data']
        check(h==book[i]['digest']==q['parent'] and q['seal']==sha(raw(z)),'changed trace')
        a=z['actions']
        seq=z['traced']
        masks=[a[str(j)] for j in range(len(seq)+1)]
        values=[area(q['metrics'][u['graph']]) for u in masks]
        check([v['path'] for v in masks]==[seq[:j] for j in range(len(seq)+1)],'stale prefix')
        stats.update(parents=1,maps=len(q['metrics']),cpu=q['cpu'])
        if len(seq)<2 or not all(values):continue
        stats['tested']+=1
        if values[-1]<min(values[:-1]) and max(values[1:-1])>values[0]:
            wanted.append(i)
    check([i for i,h,q in edits]==wanted,'incomplete candidate screen')
    variants={}
    for i,h,q in edits:
        p=q['program']
        t=traces[i][-1]['data']
        check(h==p['parent']==book[i]['digest'] and q['seal']==sha(raw(p)) and
              t['traced']==p['path'] and t['actions']['classic']['graph']==p['original'],'wrong edited graph')
        candidates=p['programs']
        check(set(q['metrics'])=={z['graph'] for z in candidates if 'graph' in z},'wrong priced set')
        variants[i]=q
        stats.update(scanned=1,extra=len(q['metrics']),cost=q['cpu'])
        k=p['path']
        if len(k)!=2:continue
        stats['two']+=1
        if k[0]==k[1]:continue
        check([z['path'] for z in candidates]==[None,[],k,k[:1],k[1:],k[::-1]],'missing permutation')
        costs=[area(q['metrics'].get(z.get('graph'))) for z in candidates]
        if all(costs):
            f,b,y,u,v,w=costs
            stats.update(complete=1,both=min(u,v)>b,strict=(min(u,v)>b and y<min(f,b,w)))
    if show:print('mapping',dict(stats))
    emitted={}
    stable=[]
    for i,h,q in receipts:
        check(i in d['indices'] and h==book[i]['digest'] and q['index']==i,'parent')
        p=variants[i]['program']
        check(q['seal']==variants[i]['seal'] and q['source']==p['original'],'binding')
        key=(i,q['trial'],q['graph'])
        check(key not in emitted,'duplicate')
        emitted[key]=q
        z=q.get('physical',{})
        stable.append([key,q['verified'],q['candidate'],q.get('result_impl',{}).get('sha'),
             physical(q),z.get('slack'),z.get('routed.v'),z.get('routed.def')])
    paid=collections.Counter()
    for i in d['indices']:
        p=variants[i]['program']
        trials=[]
        for j in (0,1):
            row=[]
            for s in p['programs']:
                if 'graph' not in s:
                    row.append(None)
                    continue
                v=emitted[i,j,s['graph']]
                y=v.get('physical',{})
                row.append((physical(v),y.get('slack'),y.get('routed.v'),y.get('routed.def')))
            trials.append(row)
        good=trials[0]==trials[1] and all(x and x[0] for x in trials[0])
        if show:
            costs=[x[0] if x else None for x in trials[0]]
            print(i,p['path'],good,costs)
        paid.update(tested=1,reproduced=int(good))
    if show:print('layout',dict(paid),len(receipts),round(sum(q['cpu'] for _,_,q in receipts),3))
    return sha(raw([d['indices'],[(i,q['seal'],q['metrics']) for i,h,q in traces+edits],stable]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path)
    p.add_argument('--compare',type=Path)
    p.add_argument('--indices',type=int,nargs='+',default=[39,331,346])
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    target=ROOT/'weave/results/ordered.json.gz'
    if a.export:
        d=collect(a.export,a.indices)
        review(d,a.preview)
        body=raw(d)
        check(b'/tmp/' not in body and b'/home/' not in body,'local paths')
        if a.preview:raise SystemExit(0)
        if target.exists():check(gzip.decompress(target.read_bytes())==body,'inconsistent backup')
        else:target.write_bytes(gzip.compress(body,compresslevel=6,mtime=0))
    data=json.loads(gzip.decompress(target.read_bytes()))
    digest=review(data)
    if a.compare:check(review(collect(a.compare,data['indices']),False)==digest,'different result')
    print(digest)
