"""Recheck a new candidate on a previously repeated common floorplan.

Rerun both mappings, both source proofs and two candidate layouts.
Reuse original layout receipts only if both reconstructed mapped
netlists, environment, original source and die exactly match them.
"""
from longcheck import (Path,require,argparse,sha,generate,MAPS,cpu,sources,json,re,
                  code as evaluator,allowance)
from native import (raw,time,tempfile,environment,audit,route,consistent,write)
from types import SimpleNamespace


def code():return sha(Path(__file__).read_bytes()+evaluator().encode())


def measure_pair(a,src,name,top,text,note):
    root=a.out/name/a.tag/a.reference
    root.mkdir(exist_ok=True,parents=True)
    original=a.reference_root/name/a.original/a.reference
    prior=[json.loads((original/(str(j)+'.json')).read_bytes()) for j in (0,1)]
    require(all(q['done'] and q['proof']['verified'] for q in prior) and consistent(*prior),
            'need repeated valid paired measurements')
    setup=environment(a.platform)
    metadata=dict(engine=code(),source=sha(src),program=note,candidate=sha(text),
        reference=a.reference,setup=setup,interface=top,policy='native',side=a.side,
        original=a.original,reuse=[sha(raw(v['original'])) for v in prior],eqy_timeout=a.seconds)
    trials=[]
    for j,base in enumerate(prior):
        old=base['meta']
        for k in ('setup','interface','policy','side','source','reference'):
            require(raw(old[k])==raw(metadata[k]),'stale '+k)
        dest=root/(str(j)+'.json')
        v=dict(meta=metadata)
        if dest.exists():
            v=json.loads(dest.read_bytes())
            require(raw(v['meta'])==raw(metadata),'different job')
            if v.get('done'):
                trials.append(v)
                continue
        with tempfile.TemporaryDirectory(prefix='coded-') as d:
            folder=Path(d)/'audit'
            with allowance(a.seconds):proof=audit(folder,src,text,top,canonical=True,replay=True,style=a.reference)
            if 'error' in proof:proof['error']=proof['error'].replace(d,'<temporary>')
            print('audit',j,proof.get('verified'),proof.get('cpu'),proof.get('error',''),flush=True)
            v['proof']=proof
            write(dest,v)
            if proof.get('verified') and proof['result_impl']['met']:
                for k in ('source','spec','interface','top','mapping'):
                    require(raw(proof[k])==raw(base['proof'][k]),'changed '+k)
                for k in ('area','slack','sha','met','cec'):
                    require(proof['original_impl'][k]==base['proof']['original_impl'][k],'reference changed '+k)
                require(proof['original_impl']['sha']==base['original']['mapped'],'wrong physical reference')
                v['original']=base['original']
                out=Path(d)/'candidate'
                q=route(folder,out,a.platform,name='candidate',side=a.side,repair=True,targeted=False)
                if 'error' in q:q['error']=q['error'].replace(d,'<temporary>')
                if (out/'route.log').exists():q['log']=sha((out/'route.log').read_bytes())
                v['candidate']=q
                print('route',j,q.get('area'),q.get('slack'),q.get('violations'),
                     q.get('electrical_violations'),q.get('meets'),q.get('error',''),flush=True)
        v['done']=True
        write(dest,v)
        trials.append(v)
    clean=all('candidate' in v and 'original' in v for v in trials) and consistent(*trials)
    print(name,'consistent',clean,'mapped eligible',all(v['proof'].get('eligible') for v in trials),flush=True)


def main(a):
    require(re.fullmatch(r'(free|blank|steady)\.\d+\.(solo|\d+)\.(bk|sk|linear|ks)\.(mux|generate)',a.tag),
            'bad tag')
    require(re.fullmatch(r'[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*',a.original),'bad reference')
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        q=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,note=generate(src,q,a)
        print(name,a.tag,note['candidate'],flush=True)
        measure_pair(a,src,name,top,text,note)
    require(seen==set(a.only),'unknown subject')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','reference_root','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--styles',nargs='+',default=['free','blank','steady'])
    p.add_argument('--take',type=int,default=2)
    p.add_argument('--tag',required=True)
    p.add_argument('--original',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,required=True)
    p.add_argument('--seconds',type=int,default=2400)
    main(p.parse_args())
