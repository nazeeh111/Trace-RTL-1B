"""Development-only processor replay, including independent final verification.

Read a canonical, binary, combinational source. No upstream RTL or
generated processor files are included in a measurement record. A
proof of the functional graph precedes each measurement. The separate
audit command repeats implementation and verifies the emitted module
from the source, including both mapped netlists.
"""
from variants import (Alternative,Site,sha,raw,require,Path,code as variants)
from comparison import (Counter,json,time,cpu,torch,argparse,resource,library,processor,
      rtl,outcome,measure,policies,options,best,Jurors,decisions,advisors,code as screen)
from signed_rows import verify_all
import gc


def code():return sha(Path(__file__).read_bytes()+(variants()+screen()).encode())


def write(path,doc):
    q=path.with_suffix('.partial')
    q.write_bytes(raw(doc)+b'\n')
    q.replace(path)


def source(path,lib,options):
    original=path.read_bytes()
    rec,taps,proof=processor(original)
    site=Site.recovered(rec,taps)
    field=Alternative(site,lib,**options)
    return original,rec.subject,proof,field


def compare(path,lib,models,identities,a):
    t=cpu()
    opt=dict(family=a.panel,auxiliary=a.aux,move=a.move)
    src,s,proof,f=source(path,lib,opt)
    print(path.stem,s.top,'prepared',round(cpu()-t,2),bool(f.aux),flush=True)
    f.explore()
    names,respond,ablate=policies(a,models)
    jurors=Jurors.explore(f,models)
    identity=dict(engine=code(),source=sha(src),options=opt,policies=policies(a,models),
          weights=identities,panel=f.seal(),scores=jurors.signature(),instrument=a.instrument)
    doc=dict(identity=identity,top=s.top,nodes=len(f.graph),secondary=bool(f.aux),measured={},plans=f.plan,
             proofs={},adjustments=proof.get('rewrites',0),setup=cpu()-t)
    out=a.out/(path.stem+'.json')
    if out.exists():
        previous=json.loads(out.read_bytes())
        require(raw(identity)==raw(previous['identity']),'changed development run')
        doc['measured']=previous['measured']
    print(sha(raw(identity)),'queries',f.queries,len(f.graph),round(cpu()-t,2),flush=True)
    def observe(keys):
        for h,evidence in f.check(keys):
            text=rtl(s,f.graph[h])
            doc['proofs'][h]=dict(evidence=evidence,score=f.graph[h].score(),rtl=sha(text))
        missing=[h for h in keys if h not in doc['measured']]
        if missing and a.instrument=='proxy':
            doc['measured'].update(outcome({h:f.graph[h] for h in missing}))
        for h in missing:
            if a.instrument=='rtl':
                doc['measured'][h]=measure(rtl(s,f.graph[h]),s.top)
            v=doc['measured'][h]
            print('report',h[:9],f.plan[h],v.get('area'),v.get('slack'),round(cpu()-t,2),flush=True)
            write(out,doc)
        return {h:doc['measured'][h] for h in keys}
    choices,metrics=decisions(jurors,names,respond,observe,ablate)
    winners={k:best(metrics,ids) for k,ids in choices.items()}
    doc.update(nominated=choices,winners=winners,cpu=cpu()-t,peak=resource.getrusage(0).ru_maxrss)
    write(out,doc)
    for label,h in winners.items():
        v=metrics.get(h,{})
        print(path.stem,label,h[:9] if h else 'none',v.get('area'),v.get('slack'),flush=True)


def select(path,previous,selection,lib):
    doc=json.loads(previous.read_bytes())
    config=doc['identity']
    require(config['engine']==code(),'unexpected implementation')
    src,s,proof,field=source(path,lib,config['options'])
    require(config['source']==sha(src) and doc['top']==s.top,'source mismatch')
    h=doc['winners'][selection]
    require(h and h==best(doc['measured'],doc['nominated'][selection]),'no eligible selection')
    plan=doc['plans'][h]
    g=field.emit(plan)
    text=rtl(s,g)
    require(sha(g.binary())==h and sha(text)==doc['proofs'][h]['rtl'],'program changed')
    evidence=verify_all(field.site,g,field.aux)
    return src,s,text,h,doc['measured'][h],evidence


def check(a):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'independent'))
    import audit
    import aiger_adapter
    from longcheck import allowance
    src,s,text,h,v,proof=select(a.source,a.previous,a.policy,library())
    t=cpu()
    print(a.source.stem,h,v,flush=True)
    with allowance(a.timeout),aiger_adapter.using():
        result=audit.audit(a.out,src,text,s.top,canonical=True)
    success=result.get('verified') and result.get('eqy') and result.get('sat')
    if success and 'synth_cpu' in v:
        w=result['result_impl']
        require(v['area']==w['area'] and v['slack']==w['slack'] and v['sha']==w['sha'],
                'measured circuit changed')
    print('verified',bool(success),'eligible',result.get('eligible'),result.get('error'),
          result.get('original_impl'),result.get('result_impl'),round(cpu()-t,2),flush=True)
    require(success,'failed verification')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    ps=sub.add_parser('screen')
    ps.add_argument('out',type=Path)
    ps.add_argument('sources',type=Path,nargs='+')
    ps.add_argument('--panel',choices=('original','expanded','signed','hybrid','basis','travel'),default='hybrid')
    ps.add_argument('--aux',choices=('keep','linear','bk','early','published'),default='keep')
    ps.add_argument('--move',choices=('forward','input','last'),default='forward')
    ps.add_argument('--instrument',choices=('proxy','rtl'),default='rtl')
    options(ps)
    pc=sub.add_parser('audit')
    for k in ('source','previous','out'):pc.add_argument(k,type=Path)
    pc.add_argument('--policy',required=True)
    pc.add_argument('--timeout',type=int,default=1800)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.task=='screen':
        a.out.mkdir(exist_ok=True,parents=True)
        models,signatures=advisors(a.model)
        lib=library()
        for src in a.sources:
            compare(src,lib,models,signatures,a)
            gc.collect()
    else:check(a)

