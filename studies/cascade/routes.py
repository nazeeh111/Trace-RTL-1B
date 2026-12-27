"""Carry an intervention square through RTL remapping, placement and routing.

No proposal or pair is selected by looking at mapped or routed results.
Each vertex has the identical specification, virtual timing contract and
floorplan. Records are training feedback, never deployment certificates.
"""
from interventions import (cpu,ROOT,Path,sys,config,load,connect,verify,spec,db_open,validate,require,
      specification,replay,unpack,sha,raw,time,json,zlib,code as interventions)
from physical import route,FILES
from audit import source_sat,aig,compare,implement,setup,write
import tempfile,subprocess,math,re,argparse,sqlite3,os
from collections import Counter


def code():
    files=[Path(__file__),ROOT/'audit.py',ROOT/'physical.py',ROOT/'margin.tcl',
           ROOT/'minimal.tcl',ROOT.parent/'flow.py',ROOT.parent/'parity'/'route.tcl']
    return sha(interventions().encode()+b''.join(f.read_bytes() for f in files))


def environment(platform):
    for filename,digest in FILES.items():
        require(sha((platform/filename).read_bytes())==digest,'routing platform')
    versions=[subprocess.check_output(args,text=True).strip() for args in
              [['yosys','-V'],['openroad','-version'],['sta','-version']]]
    return dict(platform=FILES,library=sha(Path(os.environ['LIB']).read_bytes()),
                version=code(),tools=versions)


def verilog(g):
    ports=dict(x=dict(direction='input',bits=list(range(g.n))),
               y=dict(direction='output',bits=list(range(len(g.out)))))
    return g.verilog('top',ports,recover=False).encode()


def side(g):
    area=max(75.,2.*g.score()[0])
    return max(40,8*math.ceil((6+math.sqrt(area/.25))/8))


def run(original,graph,platform):
    tick=cpu()
    start=time.monotonic()
    spec=verilog(original)
    rtl=verilog(graph)
    r=dict(source=sha(original.binary()),spec=sha(spec),candidate=sha(rtl),graph=sha(graph.binary()),
           top='top',side=side(original),verified=False,proof='abc')
    with tempfile.TemporaryDirectory(prefix='cascade-') as tmp:
        root=Path(tmp)
        folder=root/'source'
        setup(folder)
        (folder/'spec.v').write_bytes(spec)
        (folder/'candidate.v').write_bytes(rtl)
        try:
            source_sat(folder,'top')
            aig(folder,'spec','top')
            aig(folder,'candidate','top')
            compare(folder,'candidate')
            metrics=implement(folder,'candidate','top')
            r.update(verified=True,result_impl=metrics,
                     evidence={s:sha((folder/(s+'.log')).read_bytes()) for s in
                               ('binary','candidatecec','candidate_mappedcec')})
            write(folder/'audit.json',r)
            if platform:
                layout=route(folder,root/'physical',platform,side=r['side'],repair=True,targeted='guarded')
                if layout.get('error'):
                    layout['error']=layout['error'].replace(tmp,'<temporary>')[:120]
                r['physical']=layout
                log=root/'physical'/'route.log'
                if log.is_file():
                    data=log.read_text(errors='replace')
                    r['route_log']=sha(data.encode())
                    for k,pattern in [('wire_um',r'Total wire length\s*=\s*([\d.]+)'),
                                      ('vias',r'Total number of vias\s*=\s*(\d+)'),
                                      ('hpwl',r'HPWL\s*[:=]\s*([\d.]+)')]:
                        observations=re.findall(pattern,data,re.I)
                        if observations:r[k]=float(observations[-1])
        except (ArithmeticError,ValueError,subprocess.TimeoutExpired) as ex:
            r.update(verified=False,reason=type(ex).__name__+' '+str(ex).replace(tmp,'<temporary>')[:100])
    return dict(r,cpu=cpu()-tick,wall=time.monotonic()-start)


def approved(r):
    q=r.get('physical',{})
    return bool(r['verified'] and q.get('verified') and q.get('cec') and q.get('meets')
                and q.get('electrical_violations')==0 and q.get('violations')==0 and
                not q.get('error') and q.get('extraction') and 0.<=q['slack']<=2.)


def result_db(path,config):
    d=sqlite3.connect(path,timeout=120)
    d.executescript('''
        pragma journal_mode=wal;
        create table if not exists header (idx int primary key, config blob not null);
        create table if not exists vertices (parent text,graph text,trial int, payload blob,
                    primary key(parent,graph,trial));
    ''')
    with d:d.execute('insert or ignore into header values(0,?)',(raw(config),))
    validate(d,config)
    return d


def execute(a):
    book=load(a.book)
    charts=connect(a.data)
    verify(charts,spec(book))
    db=db_open(a.interventions)
    cfg=specification(book,a)
    validate(db,cfg)
    d=result_db(a.out,dict(protocol=cfg,platform=environment(a.platform) if a.platform else None,code=code()))
    counts=Counter()
    for j,row in enumerate(book['parts'][a.part][:a.limit]):
        if j%a.lanes!=a.lane:continue
        parent=row['digest']
        q=db.execute('select item from attempts where parent=?',(parent,)).fetchone()
        require(q,'run mapping interventions first')
        item=json.loads(zlib.decompress(q[0]))
        require(item['parent']==parent,'different experiment')
        names=['local',a.label+'1',a.label+'2',a.label+'12']
        if any(k not in item.get('arms',{}) for k in names):
            counts['no_pair']+=1
            continue
        c=config(row)
        x=charts.execute('select arrays from sample where parent=?',(parent,)).fetchone()
        circuits=replay(c,unpack(x[0]),item)
        counts['squares']+=1
        for name in names:
            graph=circuits[name]
            h=sha(graph.binary())
            for trial in range(a.repeats):
                prior=d.execute('select payload from vertices where parent=? and graph=? and trial=?',
                                (parent,h,trial)).fetchone()
                if prior:
                    r=json.loads(zlib.decompress(prior[0]))
                else:
                    r=run(c.g,graph,a.platform)
                    with d:
                        d.execute('insert into vertices values(?,?,?,?)',(parent,h,trial,zlib.compress(raw(r))))
                    counts.update(fresh=1,cpu=r['cpu'])
                require(r['graph']==h and r['source']==row['hash'],'different wiring')
                q=r.get('physical',{})
                print(a.part,j,name,trial,round(r['cpu'],2),r.get('result_impl',{}).get('area'),
                    q.get('area'),q.get('slack'),approved(r),r.get('reason') or q.get('error',''),flush=True)
    print('total',dict(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('book','data','interventions','out'):p.add_argument(f,type=Path)
    p.add_argument('--platform',type=Path)
    p.add_argument('--label',choices=['rise','flat'],default='rise')
    p.add_argument('--part',choices=['train','selection'],default='train')
    for k,v in dict(lanes=1,lane=0,first=32,second=512,limit=96,repeats=1).items():
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.lane<a.lanes and 1<=a.repeats<=2 and a.limit>0,'parameters')
    execute(a)

