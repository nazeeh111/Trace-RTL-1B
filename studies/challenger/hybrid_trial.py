"""Test the processor's hybrid panel on fresh synthetic operation tables.

The main three-slot policy, its independent single-seed control and the
first-basis rule are all static. Each adaptive policy is charged only its
own feedback. An original-panel reference and both prefit conventional
triples use the same starting graph and source as every hybrid policy.
"""
from comparison import (Path,sha,raw,require,read,parents,cpu,resource,time,Field,Site,Jurors,
    library,advisors,outcome,decisions,exhaust,stamp,torch,argparse,json,gc,show,code as decision)
from variants import Alternative,code as constructors
from basis_control import SLOTS
from cohort import TRANSFER
import gzip


TARGET='policy'
STATIC=('policy','single','shuffle','joint','scramble','linear','kernel','aig','cover','blend','size')
ADAPT=('policy','joint','scramble','kernel','linear','cover','blend')


def code():
    return sha(Path(__file__).read_bytes()+(decision()+constructors()).encode()
               +Path(__file__).with_name('basis_control.py').read_bytes())


def models(folder):
    files=[]
    for name in ('joint','scramble','policy'):
        for seed in (5171,6513,3571):
            files.append((name,folder/(name+'-'+str(seed)+'.safetensors')))
    files.append(('single',folder/'policy-5171.safetensors'))
    for name in ('kernel','linear','aig','shuffle'):files.append((name,folder/(name+'.safetensors')))
    return advisors(files)


def sample(book):
    rows=read(book)['parts']['train']
    ids=sorted(i for fam in TRANSFER for h,i in sorted((rows[i]['digest'],i)
                  for i in range(2300,2600) if rows[i]['family']==fam)[:8])
    require(len(ids)==24,'insufficient transfer families')
    return [(i,rows[i]) for i in ids]


def case(i,row,lib,nets,tables,prior=None):
    site=Site.synthetic(row)
    base=Field(site,lib).explore()
    deploy=Alternative(site,lib,family='hybrid',auxiliary='keep').explore()
    ref=exhaust.reference(base)
    require(ref==exhaust.reference(deploy) and raw(base.history[:20])==raw(deploy.history[:20]),
            'different conventional programs')
    require(deploy.queries==len(deploy.history)==base.queries==len(base.history)==60,'budget')
    methods={}
    measures={}
    plans={}
    proofs={}
    history={}
    for panel,source in [('hybrid',deploy),('original',base)]:
        controls=panel=='original'
        selectors={k:nets[k] for k in ('joint','policy')} if controls else nets
        voter=Jurors.explore(source,selectors)
        history[panel]=dict(history=source.history,seal=source.seal(),forecast=voter.signature(),
           queries=source.queries,unique=len(source.graph))
        def observe(keys):
            todo=sorted(set(keys)-set(measures))
            if todo:
                proofs.update(source.check(todo))
                pool={h:source.graph[h] for h in todo}
                require(all(sha(g.binary())==h for h,g in pool.items()),'changed graph')
                if prior is not None:new={h:prior['metrics'][h] for h in todo}
                else:new=outcome(pool)
                require(new.keys()==pool.keys() and all(v['area']>0 and len(v['net'])==64
                      for v in new.values()),'missing measurements')
                plans.update({h:source.plan[h] for h in todo})
                measures.update(new)
            return {h:measures[h] for h in keys}
        if controls:
            original,_=decisions(voter,['policy'],['joint'],observe)
            methods.update({'original_'+k:v for k,v in original.items()})
            extra=exhaust.fixed([h for p,h in base.history],site.w,tables)
        else:
            nominations,_=decisions(voter,list(STATIC),list(ADAPT),observe)
            methods.update(nominations)
            extra={'basis_first':[source.history[j][1] for j in SLOTS]}
        methods.update(extra)
        observe([ref]+[h for ids in extra.values() for h in ids])
    due={h for ids in methods.values() for h in ids}|{ref}
    require(due==proofs.keys()==measures.keys()==plans.keys(),'unexpected reports')
    data=dict(i=i,parent=row['digest'],family=row['family'],width=site.w,reference=ref,
        nominated=methods,metrics=measures,plans=plans,proof=proofs,panels=history)
    if prior is not None:require(raw(data)==raw(prior),'changed hybrid choices')
    return data


def run(a):
    t=cpu()
    wall=time.monotonic()
    rows=parents(a.book,'dev')[38:39] if a.smoke else sample(a.book)
    lib=library()
    nets,weights=models(a.weights)
    cfg=dict(code=code(),weights=weights,fixed=sha(a.fixed.read_bytes()),tech=stamp(),sample=[i for i,row in rows],
           sources=sha(raw(rows)),smoke=a.smoke,basis=SLOTS,target=TARGET)
    tables=exhaust.read_tables(a.fixed)
    if a.replay:
        prior=json.loads(gzip.decompress(a.replay.read_bytes()))
        require(raw(prior['config'])==raw(cfg) and len(prior['records'])==len(rows),'different trial')
    else:a.out.mkdir(parents=True,exist_ok=True)
    values=[]
    for pos,(i,row) in enumerate(rows):
        file=a.out/(str(i)+'.json.gz')
        if a.replay:
            record=case(i,row,lib,nets,tables,prior['records'][pos])
        elif file.exists():
            item=json.loads(gzip.decompress(file.read_bytes()))
            require(raw(item['config'])==raw(cfg) and item['record']['parent']==row['digest'],'changed protocol')
            record=item['record']
        else:
            record=case(i,row,lib,nets,tables)
            tmp=file.with_suffix('.partial')
            tmp.write_bytes(gzip.compress(raw(dict(config=cfg,record=record)),mtime=0))
            tmp.replace(file)
        values.append(record)
        print(i,row['family'],row['width'],len(values),len(record['metrics']),round(cpu()-t,2),
              round(time.monotonic()-wall,2),resource.getrusage(0).ru_maxrss,flush=True)
        gc.collect()
    summary=show(values,TARGET)
    doc=dict(config=cfg,records=values,summary=summary)
    if a.replay:require(raw(doc)==raw(prior),'analysis changed')
    else:(a.out/'hybrid.json.gz').write_bytes(gzip.compress(raw(doc),mtime=0))
    print('hybrid',sha(raw(doc)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','weights','fixed','out'):p.add_argument(key,type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--replay',type=Path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(p.parse_args())

