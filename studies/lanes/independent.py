"""Independent RTL validation and eight original mapping references for a case."""
from layouts import (load,identify,library,instance,quartet,Path,ORDER,settings,
                     environment,contrasts,require,read,raw,sha,cpu,json,time,argparse,code as layout)
from witness import (ports,verilog,read_cached,check,equal,MAPS,implement,write,tempfile)
from other_maps import repeat,valid,side
from interventions import db_open,validate,outcome


def code():
    return sha(Path(__file__).read_bytes()+layout().encode()+
        b''.join((Path(__file__).parents[1]/'cascade'/(s+'.py')).read_bytes() for s in
                 ('witness','other_maps')))


def one(a):
    book=load(a.book)
    row=book['parts'][a.fold][a.i]
    c=instance(row)
    lib=library()
    label=identify(c,lib)
    vs,group=quartet(c,row['width'],label,lib)
    require(len(group)==4,'different vertices required')
    base=group[vs['base']['hash']]
    spec=verilog(base)
    tag=dict(row=row,i=a.i,fold=a.fold,engine=code(),platform=environment(a.platform),
             spec=sha(spec),vertices=vs,label=label)
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/'evidence.json'
    if not path.exists():
        report=dict(tag=tag,proofs={},estimates=outcome(group),original={},layouts={})
    else:
        report=json.loads(path.read_bytes())
        require(raw(report['tag'])==raw(tag),'different experiment')
    if a.layout:
        db=db_open(a.layout)
        validate(db,settings(book,a.platform))
    for name in ORDER:
        h=vs[name]['hash']
        g=group[h]
        rtl=verilog(g)
        if name not in report['proofs']:
            with tempfile.TemporaryDirectory(prefix='lanes-proof-') as tmp:
                folder=Path(tmp)/'test'
                t=cpu()
                q=ports(folder,spec,rtl)
                if name=='base':
                    for k in MAPS:
                        if k=='abc':
                            report['original'][k]=q['original_impl']
                            continue
                        name_=f'peer_{k}'
                        (folder/(name_+'.v')).write_bytes(spec)
                        report['original'][k]=implement(folder,name_,'top',k)
                q.update(combined_cpu=cpu()-t)
                report['proofs'][name]=q
        q=report['proofs'][name]
        require(all(q.get(k) for k in ('all_outputs_defined','sat','eqy','verified','simulation')) and
           q['spec']==sha(spec) and q['candidate']==sha(rtl) and q['result_impl']['met'] and
           q['result_impl']['cec'],'invalid port or mapped evidence')
        if a.layout:
            values=[]
            for trial in range(2):
                v=read_cached(db,row,h,trial)
                check(v,g,rtl)
                require(v['source']==sha(base.binary()) and v['spec']==q['spec'] and
                   all(v['result_impl'][k]==q['result_impl'][k] for k in ('area','sha','slack','met','cec')),
                   'mismatched implementation')
                values.append(v)
            equal(*values)
            report['layouts'][name]=values
        print(name,q['result_impl']['area'],q['result_impl']['slack'],q['combined_cpu'],flush=True)
        write(path,report)
    rows=dict(estimate=[report['estimates'][vs[k]['hash']]['area'] for k in ORDER],
              mapped=[report['proofs'][k]['result_impl']['area'] for k in ORDER])
    if a.layout:rows['physical']=[report['layouts'][k][0]['physical']['area'] for k in ORDER]
    report.update(series=rows,interaction={k:contrasts(v) for k,v in rows.items()})
    write(path,report)
    print(rows,flush=True)
    print('portfolio',{k:(v['area'],v['slack']) for k,v in report['original'].items()},flush=True)
    if a.references:
        for i,k in enumerate(sorted(MAPS,key=lambda k:(report['original'][k]['area'],k))):
            if i%a.lanes!=a.lane:continue
            record=[]
            for j in range(2):
                trial=a.out/f'{k}-{j}.json'
                if not trial.exists():
                    q=repeat(base,a.platform,k,report['original'][k])
                    write(trial,dict(tag=sha(raw(tag)),k=k,j=j,record=q,digest=sha(raw(q))))
                r=json.loads(trial.read_bytes())
                q=r['record']
                require(r==dict(tag=sha(raw(tag)),k=k,j=j,record=q,digest=sha(raw(q))),'wrong trial')
                p=q['physical']
                require(p['spec']==sha(spec) and p['source']==sha(base.binary()) and
                        p['side']==side(base) and p['mapped']==q['mapping']['sha'],'different input')
                record.append(p)
                print(k,j,p.get('area'),p.get('slack'),p.get('error'),round(q['cpu'],2),flush=True)
            print(k,'verified',valid(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('book','platform','out'):p.add_argument(s,type=Path)
    p.add_argument('--layout',type=Path)
    p.add_argument('--references',action='store_true')
    p.add_argument('--fold',default='selection',choices=['selection','train'])
    p.add_argument('--i',required=True,type=int)
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--lanes',type=int,default=1)
    one(p.parse_args())
