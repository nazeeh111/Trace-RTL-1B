"""Rebuild exploratory processors and repeat source and physical audits.

An improvement on a timing-ineligible default stays in the rescue table.
This experiment cannot authorize replacement of any submitted RTL.
"""
from capability import (Path,bindings,members,library,programs,Problem,unique,validate,cpu,
        raw,sha,time,write,argparse,json,proof,build,require,code as compiler)
from matrix import disjoint,tempfile
from routes import environment
from audit import audit,MAPS
from physical import route


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


def propose(task,label):
    _,phase,index,tree,method=label.split('.')
    modes=tuple(bindings(z,int(phase)) for z in task.mode)
    lib=library()
    if index=='d':signals=disjoint(modes,lib)
    else:
        plans,roles=programs(modes,lib)
        _,signals=list(unique(plans,roles,lib,modes,int(index)+1))[int(index)]
    g=build(task,modes,signals,tree,method)
    rtl=g.verilog(task.top,task.mod['ports'],recover=False).encode()
    return rtl,dict(bdd=proof(task,g),expr=signals,graph=sha(g.binary()),
                    size=g.score(),rtl=sha(rtl),recipe=label)


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    for key,src in members(a):
        start=cpu()
        task=Problem(src)
        for label in a.tag:
            if label.split('.')[0]!='join':raise ValueError('generator')
            text,recipe=propose(task,label)
            rec=dict(program=recipe,source=sha(src),timing_reference=a.reference,
                     setup=environment(a.platform),generator=code())
            for j in range(a.repeat):
                tag=a.out/(key+'-'+label+'-'+str(j)+'.json')
                row=dict(meta=rec)
                if tag.exists():
                    row=json.loads(tag.read_bytes())
                    require(raw(row['meta'])==raw(rec),'resume mismatch')
                    if row.get('done'):continue
                print('start',key,label,j,recipe['size'],recipe['graph'],flush=True)
                with tempfile.TemporaryDirectory(prefix='alu-verification-') as tmp:
                    folder=Path(tmp)/'audit'
                    r=audit(folder,src,text,task.top,canonical=True,replay=True,style=a.reference)
                    r['error']=r['error'].replace(tmp,'<temporary>') if 'error' in r else ''
                    row['proof']=r
                    print('verify',label,j,r.get('verified'),r.get('timing_rescue'),
                          [(round(v.get('area',0.),3),v.get('slack')) for v in
                           [r.get('original_impl',{}),r.get('result_impl',{})]],
                          round(r['cpu'],2),r['error'],flush=True)
                    write(tag,row)
                    if a.layout and r['verified'] and r['result_impl']['met']:
                        for name in a.layout:
                            if name in row:continue
                            out=route(folder,Path(tmp)/name,a.platform,side=a.side,
                                      name=name,repair=True,targeted='guarded')
                            if out.get('error'):out['error']=out['error'].replace(tmp,'<temporary>')
                            row[name]=out
                            write(tag,row)
                            print('layout',label,j,name,out.get('verified'),out.get('area'),out.get('slack'),
                                  out.get('meets'),out.get('error',''),round(cpu()-start,2),flush=True)
                row['done']=True
                write(tag,row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',nargs='+',required=True)
    p.add_argument('--field',action='store_true')
    p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--layout',nargs='*',choices=['original','candidate'])
    p.set_defaults(lane=0,lanes=1)
    run(p.parse_args())
