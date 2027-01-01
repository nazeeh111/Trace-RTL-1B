"""Development harness for joined and directionally pruned constructions.

Synthetic rows are picked by digest within the fit split. Exposed CPU
replays require a pre-existing source whose digest matches the manifest.
Records contain no processor sources or emitted modules.
"""
import argparse,gzip,json,time,resource,random
from pathlib import Path
from dataclasses import replace
from adaptive_joint import (Site,Choice,Basis,Form,Builder,cpu,library,processor,sha,
    raw,require,stage,recipe,measure,rtl,code as builder,torch,outcome,read)
from adaptive_correlated import Directed,signed
from adaptive_digits import standalone,symbolic,DigitPlan
from cohort import parents,stamp
from rtl_replay import synthesis


def code():
    return sha(Path(__file__).read_bytes()+builder().encode())


def exposed(case,path):
    allowed=('chip04_1','chip11_1','chip12_1','chip13_1','chip15_1','chip29_1')
    require(case in allowed,'not a previously analyzed case')
    manifest=Path(__file__).resolve().parents[1]/'transfer'/'cases.json'
    spec=next(r for r in json.loads(manifest.read_bytes()) if r['id']==case)
    src=(path/spec['file']).read_bytes()
    require(sha(src)==spec['sha256'],'development source digest')
    rec,taps,proof=processor(src)
    require(rec.subject.top==spec['top'],'top module')
    return Site.recovered(rec,taps),dict(case=case,hash=sha(src),top=spec['top'],
        normalizations=proof.get('rewrites',0))


def synthetic(w,path):
    ix,r=min(((i,t) for i,t in parents(path,'fit') if t['width']==w),key=lambda z:z[1]['digest'])
    return Site.synthetic(r,True),dict(tag=r['digest'],index=ix,kind=r['family'])


def checks(w,limit):
    k=w.bit_length()-1
    rng=random.Random(92573+w)
    tested=0
    for i in range(limit):
        plan=signed(k,rng.choice(('head','binary','pairs','middle','tail')),bool(i%2),i%4)
        line=list(plan.masks)
        rng.shuffle(line)
        debits=line[:]
        if i%2:
            cuts=[0,*sorted(rng.sample(range(1,w-1),len(line)-1)),w-1]
            debits=[j-i for i,j in zip(cuts[:-1],cuts[1:])]
            rng.shuffle(debits)
        p=replace(plan,masks=tuple(line),debits=tuple(debits),order=i%3,polarity=i%2)
        for active in (True,False):
            graph=standalone(p,w,active)
            tested+=symbolic(graph,w,active)
    return tested


def panel(k,light=False):
    for q,t in [('flat1','linear'),('flat2','bk'),('mixed','published'),('static','bk')]:
        yield 'standard',recipe(q,t)
    for j,q in enumerate([Basis(),Basis(axis=1,algebra=2),Choice(),Form()]):
        if light and j==3:break
        for tree in ('early','linear','bk'):
            if light and tree!='early' and j>0:continue
            yield 'serial',recipe(q,tree)
            yield 'joined',recipe(q,tree,'join',stage(k),0)
            if tree!='early':continue
            yield 'parallel',recipe(q,tree,'separate',stage(k))
            yield 'ring',recipe(q,tree,'serial',stage(k,'debit',fuse=1),1)
            yield 'ring_join',recipe(q,tree,'join',stage(k,'debit',fuse=1),0)
            if j<2:
                for scheme in ('head','binary','pairs'):
                    yield 'directed',recipe(q,tree,'serial',signed(k,scheme),1)
                yield 'signed',recipe(q,tree,'serial',
                    DigitPlan(signed(k,'head').masks,signed(k,'head').debits,decode=2),1)
            if j>0:continue
            for mode in range(1,5):
                yield 'joined',recipe(q,tree,'join',stage(k),mode)
            for cut in (0,k//2,k):
                yield 'joined',recipe(q,tree,'join',stage(k,cut=cut),0)
            if not light:
                for kind in ('low','debit','pair','pairs'):
                    for mode in (0,2,4):
                        yield 'joined',recipe(q,tree,'join',stage(k,kind=kind),mode)
                for merge in (1,2):
                    yield 'joined',recipe(q,tree,'join',stage(k,fuse=merge),0)


def persist(path,doc):
    pending=path.with_suffix('.partial')
    pending.write_bytes(gzip.compress(raw(doc),mtime=0))
    pending.replace(path)


def trial(site,source,lib,path,light=False,remap=False):
    t0=cpu()
    w=site.w
    if not site.d:
        print('unsupported motion',source,flush=True)
        return
    f=Builder(site,lib)
    cells=list(panel(site.d.k,light))
    labels=[]
    for label,plan in cells:
        h=f.add(plan)
        labels.append(dict(label=label,hash=h,plan=plan,aig=f.graph[h].score()))
    mode='cpu-rtl' if site.rec else 'rtl' if remap else 'isolated'
    header=dict(engine=code(),source=source,stamp=stamp(),width=w,mode=mode,plans=labels)
    seal=sha(raw(header))
    print('commit',source,len(cells),len(f.graph),seal,cpu()-t0,flush=True)
    doc=dict(header=header,seal=seal,proofs={},measurements={})
    if path.exists():
        previous=json.loads(gzip.decompress(path.read_bytes()))
        require(previous['seal']==seal==sha(raw(previous['header'])),'changed study')
        doc=previous
    persist(path,doc)
    measurements=doc['measurements']
    unit=1 if site.rec or remap else 8
    for i in range(0,len(f.graph),unit):
        keys=[h for h in list(f.graph)[i:i+unit] if h not in measurements]
        if not keys:continue
        start=cpu()
        proofs=dict(f.check(keys))
        require(len(proofs)==len(keys) and all(proofs.values()),'missing proof')
        doc['proofs'].update(proofs)
        p=cpu()
        if site.rec:
            for h in keys:
                text=rtl(site.rec.subject,f.graph[h])
                v=measure(text,site.rec.subject.top)
                measurements[h]=dict(v,rtl=sha(text))
        elif remap:
            measurements.update({h:synthesis(f.graph[h]) for h in keys})
        else:
            measurements.update(outcome({h:f.graph[h] for h in keys}))
        for h in keys:
            r=measurements[h]
            require(r.get('area',0)>0 and 'slack' in r,'unobserved measurement')
            label=next(row['label'] for row in labels if row['hash']==h)
            print('score',h[:9],label,r['area'],r['slack'],round(cpu()-t0,3),flush=True)
        doc.setdefault('costs',[]).append(dict(keys=keys,proof=p-start,measure=cpu()-p))
        doc['peak_kib']=resource.getrusage(0).ru_maxrss
        persist(path,doc)
    require(set(measurements)==set(doc['proofs'])==set(f.graph),'not complete')
    best={}
    for r in labels:
        name=r['label']
        v=measurements[r['hash']]
        if v['slack']<0:continue
        if name not in best or v['area']<best[name][0]:
            best[name]=(v['area'],v['slack'],r['hash'][:9])
    print('SUMMARY',w,source,best,round(cpu()-t0,3),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('book',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--widths',type=int,nargs='*',default=[])
    ap.add_argument('--checks',type=int,default=0)
    ap.add_argument('--cases',type=str,nargs='*',default=[])
    ap.add_argument('--archive',type=Path)
    ap.add_argument('--light',action='store_true')
    ap.add_argument('--remap',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True)
    start=cpu()
    lib=library()
    for w in a.widths:
        if a.checks:print('checked',w,checks(w,a.checks),round(cpu()-start,3),flush=True)
        trial(*synthetic(w,a.book),lib,a.out/(str(w)+'.json.gz'),a.light,a.remap)
    for case in a.cases:
        trial(*exposed(case,a.archive),lib,a.out/(case+'.json.gz'),a.light)

