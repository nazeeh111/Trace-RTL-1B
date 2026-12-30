"""One RTL submission per frozen three-report result on a stratified subset.

This tests whether a measured preference survives RTL round trip and a
fresh technology mapping. No result from this second flow is given back
to the policies. Pick the smallest timely first-flow result or return the
reference if none met timing. Resynthesize the shared reference once too.
Validate the generated source against its input AIG and every mapped
netlist against that source. The raw AIG also has a whole-word BDD check.
"""
from comparison import (Path,raw,sha,require,parents,argparse,cpu,resource,time,library,
    Field,Site,passed,best,paired,np,torch,db_open,stamp,json,zlib,tempfile,subprocess,
    save,gc,code as ranking)
from cohort import decode
import audit


def code():
    return sha(Path(__file__).read_bytes()+ranking().encode()+Path(audit.__file__).read_bytes())


def render(g):
    ports=dict(x=dict(direction='input',bits=list(range(g.n))),
               y=dict(direction='output',bits=list(range(len(g.out)))))
    return g.verilog('top',ports,recover=False).encode()


def synthesis(g):
    text=render(g)
    t=cpu()
    with tempfile.TemporaryDirectory(prefix='remap-') as temp:
        d=Path(temp)/'verify'
        audit.setup(d)
        (d/'spec.v').write_bytes(text)
        (d/'original.aig').write_bytes(g.binary())
        audit.aig(d,'spec','top')
        # Compare by position so the unary bit order cannot depend on bus names.
        cec=audit.run(d,'emitted',['yosys-abc','-c','cec -n original.aig spec.aig'])
        require('Networks are equivalent' in cec and 'NOT EQUIVALENT' not in cec.upper(),'emitted circuit')
        result=audit.implement(d,'spec','top',prove=True)
        require(result['cec'] and result['area']>0 and result['met']==(result['slack']>=0),'implementation')
        result.update(rtl=sha(text),emitted=True,cpu=cpu()-t)
        return result


def choose(source,arms):
    values=source['metrics']
    return {k:best(values,source['nominated'][k]) for k in arms}


def select(book,limit):
    rows=parents(book,'transfer')
    groups=sorted({row['family'] for i,row in rows})
    indices=[]
    for family in groups:
        avail=sorted((v['digest'],i) for i,v in rows if v['family']==family)
        require(len(avail)>=limit>0,'selection size')
        indices.extend(i for h,i in avail[:limit])
    return [(i,v) for i,v in rows if i in indices]


def case(db,source,arms,row,lib):
    t=cpu()
    ref=source['reference']
    entries=choose(source,arms)
    ids=sorted({ref}|{v for v in entries.values() if v})
    field=Field(Site.synthetic(row),lib)
    for h in ids:
        g=field.emit(source['plans'][h])
        require(sha(g.binary())==h and source['parent']==row['digest'],'proposal changed')
        blob=db.execute('select g from graphs where h=?',(h,)).fetchone()[0]
        require(decode(blob,h).binary()==g.binary(),'mismatched AIG')
        field.graph[h]=g
    proof=dict(field.check(ids))
    facts={h:synthesis(field.graph[h]) for h in ids}
    result=dict(i=source['i'],parent=source['parent'],family=row['family'],reference=ref,
             width=row['width'],selection=entries,proof=proof,metrics=facts,cpu=cpu()-t)
    return result,field.graph


def summary(rows,headline):
    gains={}
    valid=0
    methods={}
    for k in rows[0]['selection']:
        y=[]
        met=proposals=0
        for v in rows:
            base=v['metrics'][v['reference']]
            h=v['selection'][k]
            result=v['metrics'].get(h,{})
            met+=int(passed(result))
            proposals+=int(h is not None)
            gain=0.
            if passed(base) and passed(result):
                gain=max(0.,100.*(1-result['area']/base['area']))
            y.append(gain)
        gains[k]=np.asarray(y)
        methods[k]=dict(mean=float(gains[k].mean()),proposals=proposals,met=met,
                           improved=int((gains[k]>0).sum()))
    for k in methods:methods[k]['target_minus_this']=paired(gains[headline],gains[k])
    return dict(sources=len(rows),graphs=sum(len(x['metrics']) for x in rows),
            feasible=sum(passed(x['metrics'][x['reference']]) for x in rows),methods=methods)


def run(a):
    require(a.headline in a.arms and len(set(a.arms))==len(a.arms),'methods')
    prior=db_open(a.proxy)
    cfg=json.loads(prior.execute('select meta from job').fetchone()[0])
    require(cfg['engine']==ranking() and cfg['split']=='transfer' and cfg['tech']==stamp(),
            'incompatible first flow')
    population=parents(a.book,'transfer')
    require(cfg['parents']==sha(raw(population)),'parent population')
    rows=select(a.book,a.per_family)
    info=dict(engine=code(),proxy=sha(raw(cfg)),methods=a.arms,headline=a.headline,tech=stamp(),
           sample=[i for i,r in rows],parents=sha(raw(rows)))
    output=db_open(a.out,info)
    lib=library()
    records=[]
    t=cpu()
    start=time.monotonic()
    for i,r in rows:
        item=prior.execute('select item from records where idx=?',(i,)).fetchone()
        require(item,'missing first-flow proposal')
        src=json.loads(zlib.decompress(item[0]))
        old=output.execute('select item from records where idx=?',(i,)).fetchone()
        if old:data=json.loads(zlib.decompress(old[0]))
        else:
            data,pool=case(prior,src,a.arms,r,lib)
            save(output,i,data,pool)
        require(data['selection']==choose(src,a.arms) and data['parent']==r['digest']
                and data['proof'].keys()==data['metrics'].keys(),'replay mismatch')
        require(all(x['emitted'] and x['cec'] for x in data['metrics'].values()),'missing proof')
        records.append(data)
        print(i,r['family'],r['width'],len(records),len(data['metrics']),round(cpu()-t,3),
              round(time.monotonic()-start,2),resource.getrusage(0).ru_maxrss,flush=True)
        gc.collect()
    output.close()
    prior.close()
    results=summary(records,a.headline)
    print(json.dumps(results,indent=2),flush=True)
    if a.export:a.export.write_bytes(raw(dict(config=info,results=results))+b'\n')


def smoke(book):
    lib=library()
    row=parents(book,'dev')[0][1]
    f=Field(Site.synthetic(row),lib).explore()
    hashes=[f.prior[1],next(h for h in f.graph if not isinstance(f.plan[h]['cell'],str))]
    for h,n in f.check(hashes):
        print(h,n,synthesis(f.graph[h]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    s=sub.add_parser('check')
    s.add_argument('book',type=Path)
    r=sub.add_parser('run')
    for key in ('book','proxy','out'):r.add_argument(key,type=Path)
    r.add_argument('--export',type=Path)
    r.add_argument('--per-family',type=int,default=8)
    r.add_argument('--headline',default='joint_adapt')
    r.add_argument('--arms',nargs='+',default=['joint_adapt','joint','scramble_adapt','policy_adapt',
        'linear_adapt','kernel_adapt','ensemble_adapt','fixed','per_width','prior','small','hardware',
        'blend_adapt','joint_old_adapt'])
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.task=='check':smoke(a.book)
    else:run(a)

