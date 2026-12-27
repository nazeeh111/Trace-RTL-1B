"""Archive and verify the synthetic state-encoding study, without RTL."""
from evaluate_states import (load,recover,restore,Path,require,json,Counter,zlib,
                              reconstruct,raw,sha,argparse,time)
from transfer import manifest,nets,HERE,PART
import gzip,sqlite3,statistics,math


PUBLIC=HERE/'results'
NAMES=('first41future','first41now','first41prefix','first41local','first41forward',
       'first41uncoupled','first41shuffled','end42','medium42','medium42now')
PANEL={'dev42':('menus',64,'selection'),'paid43':('stream',64,'selection'),
       'mid44':('scale',250,'selection'),'transfer45':('transfer',100,PART)}


def write(path,buf):
    if path.exists():
        require(path.read_bytes()==buf,'different archived bytes')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_bytes(buf)
    tmp.replace(path)


def weights(root,install=False):
    out={}
    for name in NAMES:
        records=(root/name/'scores.json').read_bytes()
        report=json.loads(records)
        if install:write(PUBLIC/name/'scores.json',records)
        for k in ('initial','last','int8'):
            f=root/name/(k+'.safetensors')
            net,head=restore(f)
            require(head['meta']['cfg']==report['cfg'],'training metadata')
            entry=report['checkpoints'][k]
            h=sha(f.read_bytes())
            require(h==entry.get('sha',entry.get('sha256')),'weight mismatch')
            if install:write(PUBLIC/name/f.name,f.read_bytes())
            out[name+'/'+k]=h
    print('weights',len(out),sha(raw(out)),flush=True)
    return out


def export(root,name,book,compare=False):
    label,n,part=PANEL[name]
    d=sqlite3.connect('file:'+str(root/(name+'.sqlite'))+'?mode=ro',uri=True)
    settings=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(settings.get('manifest',settings.get('book'))==sha(raw(book)),'wrong manifest')
    if part==PART:require(raw(settings)==(HERE/'transfer.json').read_bytes(),'changed protocol')
    rows=[]
    for i,parent in enumerate(book['parts'][part][:n]):
        hit=d.execute('select item from attempts where parent=? and fold=? and idx=?',
                     (parent['digest'],part,i)).fetchone()
        require(hit,'missing entry')
        row=json.loads(zlib.decompress(hit[0]))
        require(row['digest']==parent['digest'],'changed problem')
        rows.append(row)
    require(len(rows)==n,'size')
    contents=raw(dict(settings=settings,rows=rows))
    require(all(q not in contents for q in [b'/home/',b'/tmp/',b'/Users/']),'unexpected metadata')
    path=PUBLIC/(label+'.json.gz')
    if not compare:
        write(path,gzip.compress(contents,mtime=0))
        return
    saved=json.loads(gzip.decompress(path.read_bytes()))
    require(raw(settings)==raw(saved['settings']),'different recipe')
    for first,second in zip(rows,saved['rows'],strict=True):
        for attr in ('digest','origin','sealed','metrics','failure','constant_outputs','bdd'):
            require(first.get(attr)==second.get(attr),'different evidence for '+first['digest']+' '+attr)
        for k,v in first['decisions'].items():
            ref=second['decisions'][k]
            require(v['program']==ref['program'] and v['result']==ref['result'],'proposal changed')


def summary(book,path,n,part,graphs):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    cfg=obj['settings']
    rows=obj['rows']
    require(len(rows)==n and cfg.get('manifest',cfg.get('book'))==sha(raw(book)),'study identity')
    if part==PART:require(raw(cfg)==(HERE/'transfer.json').read_bytes(),'protocol')
    actors=list(rows[0]['decisions'])
    stats={k:Counter() for k in actors}
    counts=Counter()
    for p,row in zip(book['parts'][part][:n],rows,strict=True):
        require(p['digest']==row['digest'] and set(row['decisions'])==set(actors),'parent or method')
        if graphs:recover(row,reconstruct(p))
        counts.update(cases=1,cpu=row['cpu'],wall=row['wall'],measured=row.get('measurement',0.),
                      graphs=row['candidates'],failed=int('failure' in row))
        for k,z in row['decisions'].items():
            q=z['result']
            s=row.get('metrics',{}).get(q['hash'],{})
            stats[k].update(cpu=z['cpu'],proxy=q['units'],calls=z['calls'],aig=q['aig'])
            if s.get('slack',-1)>=0:
                stats[k].update(clean=1,area=s['area'],slack=s['slack'])
    print(path.stem,dict(counts),flush=True)
    for k in actors:
        baseline=(('analytic.32' if k.endswith('.32') else 'analytic32')
                  if k.endswith('32') else 'analytic')
        t=stats[k]
        gains=[]
        if baseline in actors:
            for row in rows:
                r=row.get('metrics',{})
                a,b=[r.get(row['decisions'][d]['result']['hash'],{}) for d in [k,baseline]]
                if min(a.get('slack',-1.),b.get('slack',-1.))>=0:gains.append(100*(1.-a['area']/b['area']))
        print(k,t['clean'],round(t['area'],4),t['proxy'],round(t['cpu'],4),t['calls'],len(gains),
              round(statistics.mean(gains),4) if gains else None,
              sum(z>0 for z in gains),sum(z<0 for z in gains),flush=True)


def run(a):
    parent=a.install or a.compare or PUBLIC
    book=load(parent/'manifest.json.gz')
    if a.install:write(PUBLIC/'manifest.json.gz',(parent/'manifest.json.gz').read_bytes())
    digests=weights(parent,bool(a.install))
    if a.compare:require(digests==weights(PUBLIC),'different checkpoint bytes')
    _,checks=nets(PUBLIC)
    require(raw(manifest(book,checks))==(HERE/'transfer.json').read_bytes(),'preregistration')
    for key in a.panels:
        label,n,part=PANEL[key]
        if a.install or a.compare:export(parent,key,book,bool(a.compare))
        summary(book,PUBLIC/(label+'.json.gz'),n,part,a.graphs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--compare',type=Path,help='Verify new execution against committed evidence')
    mode.add_argument('--install',type=Path,help='Copy the allowlisted model files and synthetic receipts')
    p.add_argument('--graphs',action='store_true')
    p.add_argument('--panels',nargs='+',choices=list(PANEL),default=list(PANEL)[:3])
    run(p.parse_args())
