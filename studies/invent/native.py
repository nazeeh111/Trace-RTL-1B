"""Matched resizer-only physical flow for a separately reported rescue.

This run is separate from the earlier registered guarded-sizing panels.
Both sides use the standard design and timing resizers. An invalid run
retains its failure and cannot supply a physical area estimate.
"""
from verify import (Path,argparse,Problem,members,propose,environment,require,raw,sha,
                    code as origin,write,audit,json,cpu,time,tempfile,route,MAPS)
from physical import consistent


def code():return sha(Path(__file__).read_bytes()+origin().encode())


def measure(a,task,src,text,note,key):
    rec=dict(program=note,source=sha(src),reference=a.reference,interface=task.top,
             setup=environment(a.platform),generator=code(),side=a.side,policy='native')
    root=a.out/key/a.tag/a.reference
    root.mkdir(parents=True,exist_ok=True)
    trials=[]
    for j in range(2):
        path=root/(str(j)+'.json')
        row=dict(meta=rec)
        if path.exists():
            row=json.loads(path.read_bytes())
            require(raw(row['meta'])==raw(rec),'different inputs')
            if row.get('done'):
                trials.append(row)
                continue
        with tempfile.TemporaryDirectory(prefix='alu-native-') as tmp:
            folder=Path(tmp)/'audit'
            q=audit(folder,src,text,task.top,canonical=True,replay=True,style=a.reference)
            if 'error' in q:q['error']=q['error'].replace(tmp,'<temporary>')
            print('proof',j,q.get('verified'),q.get('cpu'),q.get('error',''),flush=True)
            row['proof']=q
            write(path,row)
            if q.get('verified') and q['result_impl']['met']:
                for name in ('candidate','original'):
                    if name in row:continue
                    out=Path(tmp)/name
                    v=route(folder,out,a.platform,name=name,side=a.side,repair=True,targeted=False)
                    log=out/'route.log'
                    if log.is_file():
                        v['log']=sha(log.read_bytes())
                        if v.get('error'):print('diagnostic',log.read_text(errors='replace')[-430:],flush=True)
                    if v.get('error'):v['error']=v['error'].replace(tmp,'<temporary>')
                    row[name]=v
                    write(path,row)
                    print('route',name,j,v.get('area'),v.get('slack'),v.get('violations'),
                          v.get('electrical_violations'),v.get('meets'),v.get('error',''),flush=True)
        row['done']=True
        write(path,row)
        trials.append(row)
    clean=all('original' in r and 'candidate' in r for r in trials) and consistent(*trials)
    print(key,'twice',clean,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--field',action='store_true')
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--reference',choices=MAPS,default='explore')
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--tag',required=True)
    p.set_defaults(lane=0,lanes=1)
    a=p.parse_args()
    for key,src in members(a):
        t=Problem(src)
        text,note=propose(t,a.tag)
        measure(a,t,src,text,note,key)
