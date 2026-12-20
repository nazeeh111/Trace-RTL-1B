"""Generate the preregistered three-proposal budgets without reading evaluation designs."""
import json
from pathlib import Path

def programs():
    main=dict(method='assemble',guard='paired-f17',word='word3000',price='phase9',
              pair='switch-1b',contraction=1,beam=8)
    def series(*,correct=None,**options):
        cfg=dict(main,**options)
        first=dict(cfg,cross='preferred',cross_sites=80,windows=False,relax=True)
        second=dict(cfg,coding='copy',windows=False,unique=True)
        third=dict(cfg,intervention='preferred',sites=56,unique=True,
                   prefix='scan-joint-127',target_ns=1.45,factor='factor-shared-71')
        if correct:third['correction']=correct
        return [first,second,third]
    plans={}
    # Causal comparisons hold the rest of the decoder fixed.
    correction='triangle-exact-137'
    plans['trace']=series(correct=correction)
    plans['int8']=series(correct=correction,int8=True)
    plans['off']=series(correct=correction,ablation='off')
    plans['shuffle']=series(correct=correction,ablation='shuffle')
    for key,pair in [('one','switch-1'),('thirtytwo','switch-32')]:
        plans[key]=series(correct=correction,pair=pair)
    plans['sparse']=series()
    plans['unchanged']=series(ablation='off')
    plans['compact']=series(pair='c-coverage-222')
    plans['lookahead']=series(pair='c-coverage-222',lookahead=2)
    plans['operand']=series(pair='operand-early')
    plans['fixed']=series(pair='contract',guard='fold',word='analytic',price='typed')
    plans['fixed'][2].update(prefix='cover',factor='equal')
    plans['arbiter']=series(correction='arbiter-full-191')
    plans['masked']=series(correction='arbiter-full-191',ablation='off',bypass='off')
    plans['retrained']=series(correction='arbiter-nosparse-191',ablation='off')
    # Freeze hypotheses independently of the small synthetic replay effects.
    plans['movement']=series(correction='relay-delta-317')
    plans['movement-off']=series(correction='relay-delta-317',ablation='off',bypass='off')
    plans['repair']=series(pair='c-coverage-222',correction='repair-reach-337')
    plans['forecast']=series(pair='c-coverage-222',correction='repair-reach-337',forecast=1.2)
    for name,source,learn in [('cells','trace',True),('cells-fixed','fixed',False)]:
        plans[name]=[dict(cfg,bundles=True,neural_cells=learn) for cfg in plans[source]]
    # Two cross-checks of trained, transferable changes of representation.
    for label,writer,order in [('compose','rect-physical-139','pivot-delta-68'),
                               ('greedy','greedy','identity')]:
        plans[label]=series(correct=correction)
        plans[label][0].update(writer=writer)
        plans[label][1].update(order=order,sites=64)
        plans[label][2].update(writer=writer,order=order)
    for feedback in ('counterexample','random','local'):
        plans['proof-'+feedback]=[dict(method='relation',pair='switch-1b',contraction=1,
            feedback=feedback,sites=64,beam=4,limit=7,iterations=3,abc=i) for i in (1,2,0)]
    plans['proof-change']=[dict(cfg,novelty='square') for cfg in plans['proof-counterexample']]
    for name,use in [('online',True),('ignore',False)]:
        plans[name]=[dict(method='calibrated',word='word3000',guard='paired-f17',predictor='conditional-211',
                       int8=True,price='phase9',use_observations=use) for _ in range(3)]
    plans['structural']=[dict(method='structural',style=key) for key in ('lut4','aig','simple')]
    plans['compiler']=[dict(method='compiler',variant=i) for i in (1,2,3)]
    for method in ('editor','q25','q35'):plans[method]=[dict(method=method) for _ in range(3)]
    return plans

if __name__=='__main__':
    print(json.dumps(programs(),sort_keys=True,indent=2))
