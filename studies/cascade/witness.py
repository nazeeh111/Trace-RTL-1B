"""Rebuild one synthetic paired rewrite and check every vertex independently.

This is a mechanism check selected after mapping. It cannot establish
how often a learned generator will find the rewrite. It does not publish
an optimized design or change the deployment acceptance rule.
"""
from routes import (environment,code as routing,approved,run,verilog,config,cpu,db_open,
                    validate,load,require,write,specification,json,zlib,raw,sha,time,
                    argparse,Path,ROOT)
from encode import examples,inflate
from interventions import propose
from squares import square,contrasts
from audit import audit,MAPS,implement,run as tool
from simulate import differential
import os,subprocess,tempfile


CHOICES=('local','rise1','rise2','rise12')
FIELDS=('top','side','density','source','spec','mapped','input','repair','reload_buffers','targeted',
        'verified','area','reported_area','slack','placement_slack','tie_pins','extraction','routed.def',
        'routed.v','sizing_sha','electrical_violations','violations','cec','meets')


def equal(a,b):
    require(approved(a) and approved(b),'invalid layout')
    for k in ('spec','source','candidate','graph','top','side','wire_um','vias'):
        require(a[k]==b[k],'replay disagreement '+k)
    for k in FIELDS:require(a['physical'][k]==b['physical'][k],'layout drift '+k)


def check(q,graph,rtl):
    require(q['candidate']==sha(rtl) and q['graph']==sha(graph.binary()) and approved(q),'wrong layout')
    p=q['physical']
    require(q['result_impl']['sha']==p['mapped'] and q['result_impl']['cec'] and
           q['result_impl']['met'] and q['result_impl']['slack']>=0 and
           p['spec']==q['spec'] and p['repair'] and p['targeted']=='guarded' and
           p['input']=='candidate' and p['density']==.4,'layout setup')


def read_cached(d,row,h,t):
    q=d.execute('select payload from vertices where parent=? and graph=? and trial=?',
               (row['digest'],h,t)).fetchone()
    require(q,'missing vertex')
    return json.loads(zlib.decompress(q[0]))


def ports(folder,source,rtl):
    tick=cpu()
    proof=audit(folder,source,rtl,'top',replay=False)
    require(proof.get('sat') and proof['verified'],'source or netlist proof '+str(proof.get('error')))
    # Both independently generated modules enumerate temporary wires
    # __optN. Equal temporary numbers do not name equal functions.
    # Hide internal names from EQY matching, leaving every port visible.
    script="""[gold]
read_verilog -noautowire spec.v
prep -top top
rename -hide
[gate]
read_verilog -noautowire candidate.v
prep -top top
rename -hide
[collect *]
group *
[strategy proof]
use sat
depth 1
"""
    start=cpu()
    log=tool(folder,'ports',['eqy','-f','ports.eqy'],script)
    require((folder/'ports/PASS').is_file() and 'DONE (PASS' in log,'EQY proof missing')
    proof.update(eqy=True,eqy_cpu=cpu()-start,eqy_protocol=sha(script.encode()))
    start=cpu()
    proof['simulation']=differential(folder,'top',proof['interface'])
    proof.update(sim_cpu=cpu()-start,total_with_ports=cpu()-tick)
    write(folder/'audit.json',proof)
    return proof


def replay(a):
    book=load(a.book)
    row=book['parts'][a.part][a.index]
    c=config(row,audit=True)
    r,record=examples(c)
    arms,graphs,paths=propose(c,r,a.first,a.second)
    cfg=specification(book,a)
    setup=environment(a.platform)
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    result=dict(part=a.part,index=a.index,parent=row,designs={},selected=paths['selected'],technology=setup,
                version=sha(Path(__file__).read_bytes()),steps=record,intervention=cfg)
    layouts=None
    if a.layout:
        layouts=db_open(a.layout)
        validate(layouts,dict(protocol=cfg,platform=setup,code=routing()))
    if a.maps:
        db=db_open(a.maps)
        validate(db,cfg)
        z=json.loads(zlib.decompress(db.execute('select item from attempts where parent=?',
                        (row['digest'],)).fetchone()[0]))
        require(z['arms']==arms and z['program']==paths and z['anchor']==row['hash'],'intervention changed')
        obs=z['measurements']
    else:
        from interventions import outcome
        obs=outcome({arms[k]['digest']:graphs[arms[k]['digest']] for k in CHOICES})
    evidence=square(dict(arms={k:arms[k] for k in CHOICES},measurements=obs),'rise')
    require(evidence and evidence['distinct']==4 and all(evidence['mapped']),'not an eligible square')
    result['before']=evidence
    tick=cpu()
    started=time.monotonic()
    source=verilog(c.g)
    for name in CHOICES:
        h=arms[name]['digest']
        graph=graphs[h]
        rtl=verilog(graph)
        folder=out/name
        proof=ports(folder,source,rtl)
        require(all(proof.get(k) for k in ('verified','all_outputs_defined','sat','eqy','simulation'))
               and proof['result_impl']['met'] and proof['result_impl']['cec'],
               'independent audit '+name+' '+str(proof.get('error')))
        if name=='local':
            refs={}
            for style in MAPS:
                if style=='abc':refs[style]=proof['original_impl']
                else:
                    (folder/('peer_'+style+'.v')).write_bytes(source)
                    refs[style]=implement(folder,'peer_'+style,'top',style)
            result['original']=refs
        d=dict(proof=proof,program=arms[name],layouts=[])
        for t in (0,1):
            q=read_cached(layouts,row,h,t) if layouts else run(c.g,graph,a.platform)
            check(q,graph,rtl)
            require(q['spec']==proof['spec'] and q['source']==row['hash'],'changed specification')
            for k in ('area','slack','sha','cec','met'):
                require(q['result_impl'][k]==proof['result_impl'][k],'changed map '+k)
            d['layouts'].append(q)
        equal(*d['layouts'])
        result['designs'][name]=d
        v=d['layouts'][0]
        print(name,obs[h]['area'],proof['result_impl']['area'],v['physical']['area'],
              v['physical']['slack'],v['wire_um'],v['vias'],flush=True)
    x=result['designs']
    def series(key):
        return [key(x[name]['layouts'][0]) for name in CHOICES]
    values=dict(estimate=evidence['proxy'],direct=evidence['mapped'],
                mapped=series(lambda v:v['result_impl']['area']),
                routed=series(lambda v:v['physical']['area']),
                wires=series(lambda v:v['wire_um']),vias=series(lambda v:v['vias']))
    result.update(values=values,comparison={k:contrasts(v) for k,v in values.items()},cpu=cpu()-tick,
                  wall=time.monotonic()-started,cached=bool(a.layout),gpu_seconds=0)
    write(out/'witness.json',result)
    print('deltas',{k:[v['strict'],round(v['gain'],5)] for k,v in result['comparison'].items()})
    print('source',{k:(v['area'],v['slack']) for k,v in result['original'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('book','platform','out'):p.add_argument(f,type=Path)
    for f in ('layout','maps'):p.add_argument('--'+f,type=Path)
    p.add_argument('--part',choices=['train','selection'],required=True)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--first',type=int,default=32)
    p.add_argument('--second',type=int,default=512)
    a=p.parse_args()
    require(a.index>=0,'index')
    replay(a)
