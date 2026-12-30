"""Lock the synthetic inference policies before evaluating reserved families.

Each test has a separate split, task, cost unit and denominator. The
two-edit study measures a grammar cost, never mapped or routed area.
The formula study measures generalization to other instruction sets,
not equivalence to arbitrary source modules.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SEEDS=(991,2539,8473)
MAIN='pointer'
NEURAL={
 'pointer':('swift','mix/full'),
 'random_labels':('relabeled','mix/full'),
 'fixed_position':('static','mix/full'),
 'edges_removed':('swift','mix/edge'),
 'edges_retrained':('nosend','mix/full'),
 'no_global':('blindsite','mix/full'),
 'permuted':('swift','mix/scramble'),
 'mask':('mask','mix/full'),
 'neural_both':('swift','learn/full'),
 'lower_only':('swift','hard/full'),
 'first_only':('swift','learn/whole'),
}
RULES={
 'impact':'mix/struct',
 'whole':'mix/whole',
 'cheap':'mix/cheap',
 'middle':'mix/middle',
 'random':'mix/uniform',
 'early':'halo0/whole',
 'expansive':'halo4/whole',
}
EXPRESSION={
 'residual':('a','prefix'),
 'root':('b','prefix'),
 'no_guard':('a','none'),
 'root_no_guard':('b','none'),
 'bounded':('a','bounded'),
 'root_bounded':('b','bounded'),
 'permuted':('a','prefix'),
 'untrained':('initial','prefix'),
 'uniform':('uniform','prefix'),
 'prior':('prior','prefix'),
 'prior_bounded':('prior','bounded'),
 'residual_fp':('float','prefix'),
}


def raw(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return sha256(x).hexdigest()
def digest(f):return sha(f.read_bytes())


def check(b,note):
    if not b:raise ValueError(note)


def play(seed):
    seq=[k+':'+net+str(seed)+':'+strategy for k,(net,strategy) in NEURAL.items()]
    return [*seq,*(k+':none:'+v for k,v in RULES.items())]


def arguments(data,dest,name,freeze,seed):
    labels={'a':'residual/selected.int8','b':'root/selected.int8',
            'initial':'residual/initial.int8','float':'residual/selected'}
    k,mask=EXPRESSION[name]
    net=str(data/(labels[k]+'.safetensors')) if k in labels else k
    target=dest/(name+'-'+str(seed)+'.json.gz')
    return [str(data/'tri.txt'),str(data/'intent.npz'),str(target),net,
            '--partition','test','--draws','16','--sampling_seed',str(seed),
            '--mask',mask,'--freeze',str(freeze)]+(['--roll'] if name=='permuted' else [])


def point_args(data,dest,seed):
    return [str(data/'signs.json.gz'),str(data/str(seed)),str(dest/('point'+str(seed))),
            '--labels',*play(seed),'--part','2','--n','320','--offset','0',
            '--steps','8192','32768','65536','--times','.04','.1']


def pin(data,dest,path):
    import point_search as editor
    import improvise as decoder
    points={}
    formula={}
    for seed in SEEDS:
        args=point_args(data,dest,seed)
        weights={w:digest(data/str(seed)/(w+'.safetensors'))
             for w in {line.split(':')[1] for line in play(seed)}-{'none'}}
        points[str(seed)]=dict(version=editor.code(),args=args[3:],index=digest(data/'signs.json.gz'),
                        job=digest(data/str(seed)/'job.json'),weights=weights)
    for label in EXPRESSION:
        for seed in (10413,15523,8539):
            a=decoder.parser().parse_args(arguments(data,dest,label,path,seed))
            cfg=decoder.recipe(a)
            formula[label+'-'+str(seed)]=sha(raw(cfg))
    return dict(program=digest(Path(__file__)),main=MAIN,primary_cost=65536,primary_time=.1,
               points=points,policies=sorted(set(formula.values())),formulas=formula)


def main(a):
    data=a.data.resolve()
    dest=a.out.resolve()
    path=a.plan.resolve()
    cfg=pin(data,dest,path)
    if a.register:
        check(not a.formulas and not a.point,'choose one mode')
        if not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as f:f.write(raw(cfg)+b'\n')
    check(raw(cfg)+b'\n'==path.read_bytes(),'frozen plan differs')
    print('lock',digest(path),flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    if a.point is not None:
        subprocess.run([sys.executable,str(HERE/'point_search.py'),*point_args(data,dest,a.point)],check=True)
    if a.formulas:
        import improvise as decoder
        for seed in a.samples:
            for name in a.formulas:
                options=decoder.parser().parse_args(arguments(data,dest,name,path,seed))
                if options.out.exists():
                    report=json.loads(decoder.gzip.decompress(options.out.read_bytes()))
                    check(report['partition']=='test' and
                         report['id']==cfg['formulas'][name+'-'+str(seed)],'wrong checkpoint')
                else:decoder.run(options)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out','plan'):p.add_argument(k,type=Path)
    p.add_argument('--point',choices=SEEDS,type=int)
    p.add_argument('--formulas',nargs='+',choices=tuple(EXPRESSION))
    p.add_argument('--samples',type=int,nargs='+',choices=(10413,15523,8539),default=[10413,15523,8539])
    p.add_argument('--register',action='store_true')
    main(p.parse_args())
