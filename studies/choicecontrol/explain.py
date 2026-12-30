"""Re-evaluate saved decisions with intervention weights and a feature ablation.

The ablation sets error features to their training means after freezing
the state, shortlist and perturbations. It is a diagnostic of the chosen
pair, without re-running a trajectory or any synthesis tool.
"""
from argparse import ArgumentParser
from base64 import b64decode
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from advantages import Effect,STRUCT,WIDTH,policy
from opportunity import Opportunity
from domain import checked,raw,sha


def inspect(switch,policy,strength):
    x = switch['local']
    raw_inputs = b64decode(x['features'],validate=True)
    values = np.frombuffer(raw_inputs,dtype='<f4').reshape(-1,WIDTH)
    checked(len(values) in (2,3) and np.isfinite(values).all(),'unexpected input shape')
    variant = values.copy()
    variant[:,STRUCT:] = policy.normal[0,STRUCT:]
    def classify(feats):
        y = policy(feats)
        adjustment = [x['scale']*float(v)*strength for v in y]
        if x.get('margin',0.)>0.:
            benefit = max(x['prior'][0]-p+adjustment[0]-d for p,d in zip(x['prior'],adjustment))
            if benefit<=x['margin']*x['scale']:
                return [0.,0.]
        return [adjustment[j]-adjustment[0] if j>=0 else 0. for j in x['pair']]
    delta,masked = classify(values),classify(variant)
    prices = []
    for (hand,learned,noise),v,blind in zip(switch['prices'],delta,masked,strict=True):
        checked(abs(learned-hand-v)<1.e-5,'recorded activation differs')
        prices.append(dict(prior=hand,neural=v,noise=noise,score=hand+noise+v,
                           without_error_features=hand+noise+blind))
    first,second = prices
    checked(first['prior']+first['noise']<=second['prior']+second['noise'],'hand preference')
    checked(first['score']>=second['score']-1.e-5,'learned preference')
    return dict(hand_option=first,learned_option=second,hidden=switch['different'],
                reverted=first['without_error_features']<second['without_error_features']-1.e-5)


def question(entry,model,risk):
    witness = entry['activation']
    raw_inputs = b64decode(witness['features'],validate=True)
    values = np.frombuffer(raw_inputs,dtype='<f4').reshape(-1,WIDTH)
    checked(len(values) in (2,3) and np.isfinite(values).all(),'query inputs')
    prior = witness['prior']
    scale = witness['scale']
    _,j = witness['pair']
    if isinstance(model,Opportunity):
        outputs = model(values)
        gain,loss = map(float,outputs[j-1])
        priority = scale*(gain-risk*loss)
        evidence = dict(expected_gross_improvement=gain,expected_gross_increase=loss,risk=risk)
    else:
        outputs = model(values)
        priority = prior[0]-prior[j]+scale*float(outputs[0]-outputs[j])
        evidence = dict(factual_adjustment=float(outputs[0]),rival_adjustment=float(outputs[j]))
    checked(abs(priority-entry['priority'])<1.e-5,'question priority changed')
    distinct = (witness['fixed_target'],witness['fixed_action'])!=(entry['target'],entry['action'])
    return dict(**evidence,scale=scale,constant_rule_differs=distinct,
                predicted_priority=priority,admitted=entry['applied'])


def run(a):
    data = gzip.decompress((a.results/'receipts.json.gz').read_bytes())
    summary = json.loads((a.results/'summary.json').read_bytes())
    checked(sha(data)==summary['receipts'],'receipt mismatch')
    payload = json.loads(data)
    cfg = payload['cfg']
    recipe = cfg['recipes'][a.arm]
    label = recipe['model']
    branch = recipe.get('kind')=='single'
    if branch:
        checked(recipe['budget']['strategy']=='learned','unshuffled questions required')
    else:
        checked(label.startswith('pair-') and not recipe['method'].get('scramble'),
                'needs a paired model with unshuffled scores')
    estimator = policy(a.results/'models'/label/'price.npz')
    checked(estimator.key==cfg['models'][label],'wrong weights')
    strength = recipe.get('method',{}).get('strength',1.)
    stats = Counter()
    examples = []
    for r in payload['rows']:
        origin = r['card']['family']+'-'+str(r['card']['index'])
        for slot,item in enumerate(r['arms'][a.arm]['proposals'],1):
            if a.origin and (origin!=a.origin or slot!=a.slot):
                continue
            stats.update(submitted=1)
            if branch:
                for entry in item.get('questions',[]):
                    q = question(entry,estimator,recipe['budget'].get('risk',.25))
                    stats.update(recomputed=1,different=q['constant_rule_differs'],
                                 admitted=q['admitted'],
                                 admitted_and_different=q['admitted'] and q['constant_rule_differs'])
                    if a.origin:
                        examples.append(dict(origin=origin,slot=slot,**q))
                continue
            switch = item.get('switch')
            if not switch:
                continue
            q = inspect(switch,estimator,strength)
            stats.update(recomputed=1,hidden_change=q['hidden'],reverted=q['reverted'],
                         hidden_reverted=q['hidden'] and q['reverted'])
            if a.origin:
                examples.append(dict(origin=origin,slot=slot,**q))
    return dict(protocol=summary['protocol'],arm=a.arm,stats=stats,examples=examples)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('arm')
    p.add_argument('--origin')
    p.add_argument('--slot',type=int,default=1,choices=(1,2,3))
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    text = json.dumps(run(args),sort_keys=True,indent=2)+'\n'
    if args.out:
        args.out.write_text(text)
    else:
        print(text,end='')
