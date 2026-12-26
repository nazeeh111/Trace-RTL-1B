"""Audit the paired counterexample experiment with bundled synthetic inputs.

Report parent-level uncertainty for differences in completion rate. Seeds
are repeated measurements within a problem. Recheck every produced program
and its nominal cell charge with the independent program audit.
"""
from write_audit import (Path,check,json,np,gzip,sha,read,identity,
                         batches,file_sha,load)
import sys
# Both packages provide a rollout module and a refute module.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refute import TASKS,code
from racer import restore
from unittest.mock import patch
import write_audit
import argparse
import hashlib
import torch

HERE=Path(__file__).resolve().parent
PANEL=HERE/'results'/'development.json.gz'
DATA='e77b0f526fdd5d9adef1cb99dd92063d53d0ebd7b05e8653fc74ec16b76a1d14'
STUDY=PANEL.parent/'substitutions'
SEEDS=[663,1189,2731]
ARMS=[k.replace('-','') for k in TASKS]
BUDGETS=['direct','retry','time500']


def raw(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def panel(db=None,archive=PANEL):
    if db is None:
        rows=json.loads(gzip.decompress(archive.read_bytes()))
    else:
        rows=list(batches(db,1190,'dev',3072))
    digest=hashlib.sha256()
    keys=[]
    for key,parent,kind,body in rows:
        task,example=read(body)
        check(key==identity(task) and example.verify(task)==example,'relation')
        keys.append(key)
        digest.update(repr((key,parent,body)).encode())
    check(digest.hexdigest()==DATA and len(keys)==3072 and keys==sorted(set(keys)),'development panel')
    if db is not None:
        if archive.exists():check(raw(rows)==raw(panel()),'inputs differ from regeneration')
        else:archive.write_bytes(gzip.compress(raw(rows),mtime=0))
    return rows


def dataset(archive,stop,fold,count):
    check((stop,fold,count)==(1190,'dev',3072),'wrong evaluation request')
    yield from panel(archive=archive)


def verify_weights(root,seed,cfg):
    accounting={}
    trainer=code()
    initial=None
    train=None
    updates=None
    for recipe,key in zip(TASKS,ARMS,strict=True):
        model=root/key
        report=json.loads((model/'report.json').read_text())
        meta=report['meta']
        run=meta['recipe']
        source=meta['training']
        check(meta['version']==trainer and run['label']==recipe and run['seed']==seed and
              run['contexts']=='source' and meta['parameters']==5737 and
              len(report['history'])==run['epochs']==8 and report['gpu_seconds']==0,'recipe')
        check(source['counts']['states']==13328 and source['parents']==605,'training count')
        if train is None:train,updates=source['sha'],report['updates']
        check((source['sha'],report['updates'])==(train,updates),'examples or update mismatch')
        check(set(report['weights'])=={'best','initial','final','int8'},'exports')
        for name,digest in report['weights'].items():
            path=model/(name+'.safetensors')
            check(file_sha(path)==digest,'model checksum')
            net,info=restore(path)
            if name=='initial':
                values=net.state_dict()
                if initial is None:initial=values
                check(set(initial)==set(values) and all(torch.equal(v,initial[k]) for k,v in values.items()),
                      'unpaired initial parameters')
        check(cfg['arms'][key]==['recurrent',report['weights']['best']],'different evaluated policy')
        accounting[key]=dict(cpu=report['cpu'],wall=report['wall'],peak=report['peak_kib'],
            epoch=report['best'][1],trained=report['weights']['best'])
    return accounting


def evaluate(root,rows,light=False):
    parents=sorted({v[1] for v in rows})
    index={p:i for i,p in enumerate(parents)}
    check(len(parents)==118,'parent count')
    weights=np.random.default_rng(720351).multinomial(len(parents),[1/len(parents)]*len(parents),20000)
    trials=np.bincount([index[v[1]] for v in rows])
    grouped={}
    detail={}
    training={}
    for seed in SEEDS:
        directory=root/str(seed)
        cfg,data=load(directory/'trace')
        check(cfg['data']==DATA and cfg['n']==len(rows) and set(cfg['arms'])==set(ARMS)
              and set(cfg['steps'])==set(BUDGETS) and cfg['repeats']==1,'settings')
        training[seed]=verify_weights(directory,seed,cfg)
        recorded=json.loads((directory/'audit.json').read_bytes())
        if not light:
            with patch.object(write_audit,'batches',dataset):
                report=write_audit.audit(PANEL,directory/'trace','witness')
            check(report==recorded,'independent replay')
        check(recorded['config']==cfg,'wrong audit')
        for (step,r,arm),item in sorted(data.items()):
            counts=np.zeros(len(parents),np.int64)
            check(len(item['records'])==len(rows),'missing row')
            for key,group,kind,body in rows:
                state=item['records'][key]
                check(group==state[0],'wrong parent')
                counts[index[group]]+=int(state[-1] is not None)
            totals=recorded['rows'][f'{step}-0-{arm}']
            check(int(counts.sum())==totals['accepted'] and totals['trials']==len(rows),'reported coverage')
            grouped[seed,step,arm]=counts
            detail[f'{seed}-{step}-{arm}']={k:totals.get(k,0) for k in
                   ['accepted','cheaper','costlier','saved_units','source_units','timeout','seconds']}
        print(seed,'verified',len(data)*len(rows),flush=True)
    deltas={}
    denominator=weights@trials
    for step in BUDGETS:
        for first,second in [('splice','witness'),('errors','splice'),('errors','permuted'),
                             ('cells','witness'),('cellserrors','cells'),('cellserrors','cellspermuted')]:
            delta=np.stack([grouped[s,step,first]-grouped[s,step,second] for s in SEEDS])
            # Every column is the same resampled parent across all arms and seeds.
            draws=weights@delta.mean(0)/denominator
            interval=np.percentile(draws,[2.5,97.5])
            label=f'{step}-{first}-vs-{second}'
            deltas[label]=dict(counts=delta.sum(1).tolist(),fraction=float(delta.mean(0).sum()/len(rows)),
                               percentiles=interval.tolist())
            print(label,*delta.sum(1),[round(v*100,3) for v in interval])
    return dict(data=DATA,parents=parents,rows=len(rows),details=detail,training=training,
                deltas=deltas,seed=720351,replicates=20000,checker=sha(Path(__file__).read_bytes()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=STUDY/'paired.json')
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--light',action='store_true',help='skip the expensive functional and price replay')
    args=parser.parse_args()
    torch.set_num_threads(1)
    report=evaluate(STUDY,panel(args.source),args.light)
    if args.save:
        check(not args.light,'run full verification before saving results')
        args.output.write_bytes(raw(report)+b'\n')
    else:check(raw(report)==args.output.read_bytes().strip(),'different result')
