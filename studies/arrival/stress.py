"""Measure default RTL mapping on synthetic shift and arithmetic assemblies.

The input experiments used isolated AIG mapping. This instrument starts
anew from their verified graphs, without any processor input. The worst
path is captured with per-cell loads and delays. Never interpret these
exploratory labels as source or post-route evidence.
"""
from join_costs import (Path,sha,raw,cpu,require,read,library,db_open,json,
        Counter,stamp,resource,zlib,argparse,lab,Graph,sys,sqlite3,fold,table,
        append,time,gc,code as archive)
from failure_probe import (implement,setup,diagnostic,tempfile,re)
import random
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'interleave'))
from additional_bus import fetch,open_data,reconstruct,code as layout


def code():return sha(Path(__file__).read_bytes()+(archive()+layout()).encode()+
             (HERE/'failure_probe.py').read_bytes())


def parse(text):
    path=text[text.index('Startpoint'):text.index('data arrival time')]
    steps=[]
    for row in path.splitlines():
        fields=row.split()
        if len(fields)<8 or not fields[0].isdigit() or fields[-1] in ('(in)','(out)'):continue
        kind=fields[-1][1:-1]
        require(re.fullmatch('[A-Z0-9_]+',kind),'unknown gate')
        count=int(fields[0])
        cap,rise,delta,total=map(float,fields[1:5])
        steps.append([kind,count,cap,rise,delta])
    require(len(steps)>0,'empty path')
    longest=max(steps,key=lambda t:t[-1])
    price=sum(t[-1] for t in steps)
    loaded=[t for t in steps if t[1]>=12]
    load=sum(t[-1] for t in loaded)
    return dict(path=steps,delay=round(price,7),heavy=round(load,7),
            bottleneck=longest[0],peak=longest[-1],pins=max(t[1] for t in steps))


def label(g):
    text=lab.verilog(g)
    with tempfile.TemporaryDirectory(prefix='measure-alu-') as temp:
        d=Path(temp)/'run'
        setup(d)
        (d/'candidate.v').write_bytes(text)
        m=implement(d,'candidate','top',prove=False)
        slack,report=diagnostic(d,'top',m['constants'])
        require(slack==m['slack'],'diagnostics changed timing')
        info=parse(report)
        require(abs(info['delay']-(1.8-slack))<.0002,'unaccounted timing')
        return dict(m,rtl=sha(text),**info)


def selected(row,x,n):
    eligible={h for h,y in x['metrics'].items()
                  if 'area' in y and x['detail']['valid'].get(h)}
    # First take both a separated and a coupled construction at random.
    # Fill the rest by a deterministic shuffle independent of label values.
    by={True:[],False:[]}
    taken=[]
    r=random.Random('load.feedback/2/'+row['digest'])
    for key,p in sorted(x['detail']['programs'].items()):
        if p['graph'] in eligible:by[key.endswith('/parallel')].append(p['graph'])
    for b in [True,False]:
        if by[b]:taken.append(r.choice(by[b]))
    pool=sorted(eligible-set(taken))
    r.shuffle(pool)
    return list(dict.fromkeys(taken+pool))[:n]


def observe(a):
    lab.torch.set_num_threads(1)
    book=read(a.book)
    source,cfg=open_data(book,a.bank)
    lib=library()
    options=dict(engine=code(),training=sha(raw(book)),protocol=stamp(),source=cfg,count=a.count)
    db=db_open(a.out,options)
    stats=Counter()
    start=cpu()
    for i in range(a.start,a.end,a.stride):
        row=book['parts']['train'][i]
        key=(row['digest'],'train',i)
        data=fetch(source,key)
        require(data and data['parent']==key[0],'missing earlier measurement '+str(i))
        current=fetch(db,key)
        planned=selected(row,data,a.count)
        if not current:
            current=dict(parent=key[0],source=sha(raw(data)),planned=planned,
                 metrics={},cpu=0.,bits=data['detail']['width'])
        require(current['source']==sha(raw(data)) and planned==current['planned'],'changed measurement')
        if set(current['metrics'])!=set(planned):
            t=cpu()
            _,pool=reconstruct(row,data,lib,cfg)
            for h in planned:
                if h in current['metrics']:continue
                current['metrics'][h]=label(pool[h])
                current['cpu']+=cpu()-t
                current['peak']=resource.getrusage(0).ru_maxrss
                with db:db.execute('insert or replace into attempts values(?,?,?,?)',
                         (*key,zlib.compress(raw(current),5)))
                t=cpu()
            gc.collect()
        if not planned:
            with db:db.execute('insert or replace into attempts values(?,?,?,?)',
                        (*key,zlib.compress(raw(current),5)))
        stats.update(parents=1,cpu=current['cpu'])
        for m in current['metrics'].values():
            stats.update(graphs=1,bad=m['slack']<0,load=m['heavy']>.7,outlier=m['peak']>.5,
                         pins=m['pins']>=32)
        print(i,dict(stats),round(cpu()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','bank','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=128,stride=1,count=3).items():
        p.add_argument('--'+k,type=int,default=v)
    observe(p.parse_args())
