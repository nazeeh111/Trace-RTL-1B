"""Calibrate on 16 groups and predict the next 16 from graphs alone.

Twelve rows have earlier mapping supervision and four have neither
mapping nor placement targets in this fit. These are internal synthetic
diagnostics. Preregister all six training runs and all ranking decisions.
"""
import refinement as r
from refinement import (Path,boot,raw,sha,digest,read,load,code,test,priority,routed,stack,
       require,native_grid,torch,lanes,np,json,MODES,io,role,cpu,metadata,argparse)
from unittest.mock import patch


def data(a):
    scope=native_grid.schedule()[16:]
    trained=json.loads((a.weights/'parents.json').read_bytes())
    require(len(scope)==16 and {v['idx'] for v in trained['physical']}==set(native_grid.schedule()[:16])
        and not set(scope)&{v['idx'] for v in trained['physical']},'previous placement target')
    store=read(a.input)
    header=metadata(store)
    require(header['code']==lanes.code() and header['dequant'] and
            header['model']==digest(lanes.WEIGHT),'features')
    rows=[]
    samples=[]
    for i in scope:
        parent,family,buf=store.execute('select parent,family,body from examples where idx=?',(i,)).fetchone()
        with np.load(io.BytesIO(buf),allow_pickle=False) as f:
            x,b,s=[f[k][:8] for k in ('x','base','score')]
            keys=[v.tobytes().hex() for v in f['identity'][:8]]
        require(len(keys)==len(x)==8 and role(i) in ('fitting','diagnostic'),'address count')
        old=trained['mapping'][i]
        require(old['idx']==i and old['parent']==parent and old['role']==role(i),'mapping attestation')
        rows.append(dict(idx=i,parent=parent,family=family,role=role(i),graphs=keys))
        samples.append((x,b,s,np.ones((8,2,2),dtype=np.float32)))
    store.close()
    used={h for row in trained['physical'] for h in row['graphs']}
    probe={h for row in rows for h in row['graphs']}
    require(not used&probe,'prior routing observation')
    return stack(rows,samples),header,[sha(raw(trained[k])) for k in ['mapping','physical']]


@torch.no_grad()
def forecast(a):
    group,header,folds=data(a)
    initial=code()
    pred={}
    checks={}
    inputs=group.items()
    for j,label in enumerate(lanes.HEADS):pred['prior_'+label]=inputs[2][:,:,j].log()
    pred['size']=torch.stack((inputs[3][:,:,0].log(),torch.zeros_like(inputs[3][:,:,0])),-1)
    with patch.object(r,'code',lambda:initial):
        for objective in ('contrast','point'):
            for seed in (6511,8431,9067):
                for mode in MODES:
                    key=f'{objective}-{seed}/{mode}'
                    f=a.weights/(key+'.safetensors')
                    net,meta=load(f)
                    require(meta['mode']==mode and meta['objective']==objective and meta['seed']==seed
                      and meta['data']['records']==folds and meta['data']['book']==header['root']['data'],
                      'model provenance')
                    checks[key]=digest(f)
                    pred[key]=net(*inputs)
    require(code()==initial,'changed pricing rule')
    return group,pred,header,dict(version=sha(Path(__file__).read_bytes()),engine=initial,
            checkpoints=checks,cohort=group.rows,training=folds,
            rule='first and first three addresses, unchanged result scores zero',
            comparison=['contrast/routed','contrast/mapped','contrast/shuffle','point/routed','size'],
            predictions={k:dict(order=priority(v).argsort(dim=-1,stable=True).tolist(),
                    logs=sha(v.numpy().tobytes())) for k,v in pred.items()})

def decide(a):
    boot()
    t=cpu()
    cohort,pred,header,record=forecast(a)
    payload=raw(record)+b'\n'
    if a.seal:
        require(not a.routes and not a.out,'seal without measurements')
        if not a.plan.exists():
            with a.plan.open('xb') as f:f.write(payload)
    require(a.plan.read_bytes()==payload,'prediction mismatch')
    print('frozen',sha(payload),len(pred),len(cohort.rows),round(cpu()-t,3),flush=True)
    if a.seal:return
    require(a.routes and a.out,'supply the route receipts and destination')
    db=read(a.routes)
    cfg=metadata(db,'config','header')
    require(cfg['study']==header['root'] and cfg['version']==native_grid.version() and cfg['draw']==0,
           'changed layout procedure')
    for i,row in enumerate(cohort.rows):
        labels,valid,receipts=routed(db,row['parent'],row['graphs'])
        row.update(eligible=valid,receipts=receipts,results=labels.tolist())
        cohort.y[i]=torch.as_tensor(labels)
    db.close()
    report=dict(plan=sha(payload),engine=record['engine'],rows=cohort.rows,results={})
    for name,indices in [('all',torch.arange(len(cohort.rows))),('mapped_fitting',cohort.choose('fitting')),
            ('withheld',cohort.choose('diagnostic'))]:
        require(len(indices)=={'all':16,'mapped_fitting':12,'withheld':4}[name],'stratum count')
        metrics={k:dict(rtl=test(v[indices],cohort,indices,0),route=test(v[indices],cohort,indices,1))
                 for k,v in pred.items()}
        report['results'][name]=metrics
        for tag in record['comparison']:
            selected=[x['route'] for k,x in metrics.items() if k==tag or
                    (k.split('-')[0]+'/'+k.split('/')[-1])==tag]
            require(len(selected)==(1 if tag=='size' else 3),'seed coverage')
            print(name,tag,*[round(float(np.mean([x[f] for x in selected])),4) for f in
                 ['first','three','failed','ceiling']],flush=True)
    r.atomically(a.out,report)
    print('verified',digest(a.out),cpu()-t,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','weights','plan']:p.add_argument(name,type=Path)
    for name in ['routes','out']:p.add_argument('--'+name,type=Path)
    p.add_argument('--seal',action='store_true')
    decide(p.parse_args())
