"""Check how the primary single-deviation writer was chosen on development."""
from argparse import ArgumentParser
import json
from pathlib import Path
from domain import raw,sha,checked

VARIANTS = ('learned','gated','paired','mixed','blind_gate')


def elect(folder):
    summary = json.loads((folder/'summary.json').read_bytes())
    lock = json.loads((folder/'lock.json').read_bytes())
    checked(summary['protocol']==sha(raw(lock)) and summary['split']=='dev' and summary['n']==60,
            'development summary')
    scores = summary['panel']
    ranks = [(scores['3']['scores'][name]['gain'],scores['1']['scores'][name]['gain'],name)
             for name in VARIANTS]
    ranking = sorted(ranks,reverse=True)
    return ranking,lock['recipes'][ranking[0][2]]


def controls(final,dev,recipe):
    """The primary comparison may change only the nomination rule."""
    methods = final['recipes']
    primary = final['primary']
    checked(final['fold']=='test' and final['limit']==180 and final['slots']==3,
            'unexpected budget')
    checked((primary['left'],primary['right'],primary['slots'])==('learned','hand',3),
            'primary comparison')
    checked(methods['learned']==recipe and recipe['kind']=='single','wrong transfer policy')
    model = recipe['model']
    checked(final['models'][model]==dev['models'][model],'different development weights')
    budget = recipe['budget']
    checked(budget['queries']==1 and budget['strategy']=='learned' and
            recipe.get('method',{})=={},'unexpected planning rule')
    for tag,strategy,rounds in [('hand','impact',8),('nearest','nearest',8),
                               ('wide','impact',16),('joint','joint',8)]:
        expected = dict(kind='single',budget=dict(budget,strategy=strategy),method=dict(rounds=rounds))
        checked(methods[tag]==expected,'fixed budget mismatch')
    checked(methods['scramble']==dict(recipe,budget=dict(budget,strategy='scrambled')),
            'scramble changed the parameters')
    checked(methods['static']==dict(recipe,method=dict(rounds=8,observable='off')),
            'static search differs')
    checked(methods['static_hand']==dict(methods['hand'],method=dict(rounds=8,observable='off')),
            'static hand search differs')
    other = 'feedback' if 'blind' in model else 'blind'
    for tag in ('replicate','permuted','proxy',other):
        name = methods[tag]['model']
        checked(methods[tag]==dict(recipe,model=name) and
                final['models'][model]!=final['models'][name],'unmatched ablation')
    checked(methods['replicate']['model'].rsplit('-',1)[0]==model.rsplit('-',1)[0],
            'replication objective differs')
    checked('shuffle' in methods['permuted']['model'] and 'proxy' in methods['proxy']['model'],
            'ablation targets')
    checked(('blind' in methods[other]['model'])!=('blind' in model),'error input mask')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    args = p.parse_args()
    order,recipe = elect(args.results/'development')
    final = json.loads((args.results/'lock.json').read_bytes())
    dev = json.loads((args.results/'development/lock.json').read_bytes())
    controls(final,dev,recipe)
    print('development averages, up to three then first')
    for three,one,name in order:
        print(name,round(three,6),round(one,6))
    print('transfer',recipe)
