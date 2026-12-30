"""Audit all released initializations, final tensors and local truth tables."""
from edge_train import (Path,sha,raw,digest,require,np,torch,json,Inverse,export,restore,
        argparse,boot,cpu,edge_net)
from edge_audit import (code,SEEDS,MODES,local_law,INVERSE)
import edge_train
from collections import defaultdict

ROOT=Path(__file__).resolve().parent/'results'
LOCK='47042169cb47f675247051fbeacf8de4a6c488068cb727123c42f3163ca292cc'


def check(recreate=False):
    boot()
    started=cpu()
    header=json.loads((ROOT/'audit.json').read_bytes())
    expect={name+'-'+str(seed) for name in MODES for seed in SEEDS}
    require(sha(raw(header))==LOCK and header['engine']==code() and
        set(header['arms'])==expect and header['inputs']==INVERSE==digest(ROOT/'edits.npz'),
        'incorrect experiment')
    result=defaultdict(list)
    for name in MODES:
        for seed in SEEDS:
            key=name+'-'+str(seed)
            record=header['arms'][key]
            folder=ROOT/'models'/key
            trial=json.loads((folder/'training.json').read_bytes())
            spec=trial['plan']
            require(trial['fp32']==record['fp32']==digest(folder/'net.safetensors') and
                trial['int8']==record['int8']==digest(folder/'net.int8.safetensors') and
                spec['policy']==dict(mode=name,d=48) and spec['code']==edge_train.code() and
                spec['seed']==seed and spec['training']==INVERSE and
                [r[0] for r in trial['steps']]==list(range(1,801)),'training plan')
            torch.manual_seed(seed)
            initial=Inverse(**spec['policy'])
            f=folder/'initial.safetensors'
            recipe=dict(stage='initial',seed=seed,policy=initial.spec)
            if recreate and not f.exists():export(initial,f,recipe,False)
            loaded,meta=restore(f)
            require(meta['plan']==recipe and torch.equal(initial(),loaded()),'initialization')
            for k,v in initial.state_dict().items():
                require(torch.equal(loaded.state_dict()[k],v),'initial tensor')
            net,full=restore(folder/'net.safetensors')
            q=local_law.Law(folder/'net.int8.safetensors',False)
            require(q.info['plan']==spec==full['plan'] and q.info['quant'] and
                    not full['quant'] and raw(q.proof)==raw(record['local']),'export')
            require(len(json.loads((folder/'choices.json').read_bytes()))==192==
                    trial['test']['requests'],'development count')
            result[name].append([q.proof['correct'],trial['test']['first']])
        print(name,result[name],flush=True)
    print('checked',len(expect),LOCK,'cpu',round(cpu()-started,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-initial',action='store_true',help='materialize deterministic initial tensors')
    check(p.parse_args().export_initial)
