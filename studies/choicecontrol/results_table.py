"""Render the complete transfer tables from the locked, portable summary."""
import argparse
import json
from pathlib import Path
from domain import checked, sha, raw


def print_tables(folder):
    summary = json.loads((folder/'summary.json').read_bytes())
    lock = json.loads((folder/'lock.json').read_bytes())
    checked(sha(raw(lock)) == summary['protocol'], 'protocol mismatch')
    checked(lock['fold'] == 'test', 'transfer tables require the test archive')

    def scores(k):
        return summary['panel'][str(k)]['scores']

    print('# All control synthesis comparisons')
    print()
    print('The [study](README.md) selected `learned` on development. The [primary test](results/lock.json)')
    print('compares it with `hand` using up to three submissions. All other contrasts')
    print('are exploratory. The [summary](results/summary.json) includes every method')
    print('and the [replay guide](REPLAY.md) explains how to reproduce the scores.')
    print()
    print('## Savings from the fixed Shannon source')
    print()
    print('First and three are mean percentages saved per parent after source fallback.')
    print('Signed includes regressions before fallback. Smaller and larger count parents')
    print('whose best of up to three submissions beat or lost to the source before')
    print('fallback. Total area sums the selected circuits after fallback,')
    print('including each retained source. CPU columns are charged seconds per parent,')
    print('including setup and excluding independent verification. The first-submission')
    print('score uses the same search as the three-submission score.')
    print()
    reference = scores(3)['learned']
    print(f"The source area sums to {reference['ref']:.3f} over {summary['n']} parents.")
    print()
    print('| Arm | First | Three | Signed, three | Smaller | Larger | Total area | CPU mean | CPU max |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name in sorted(scores(3), key=lambda name:-scores(3)[name]['gain']):
        x,y = scores(1)[name], scores(3)[name]
        print(f"| `{name}` | {x['gain']:.3f}% | {y['gain']:.3f}% | {y['signed']:.3f}% | "
              f"{y['accepted']} | {y['losses']} | {y['area']:.3f} | "
              f"{y['mean_charged']:.2f} | {y['max_charged']:.2f} |")
    print()
    print('## Paired comparisons')
    print()
    print('Differences subtract the named control from `learned` in percentage points.')
    print('Positive means greater savings for `learned`. The intervals resample entire')
    print('families 20,000 times. The two-sided sign-flip calculation enumerates all')
    print('256 family sign patterns under symmetry. No multiplicity correction is applied.')
    print()
    print('| Control | Slots | Win, loss, tie | Difference | 95% family interval | Sign-flip p |')
    print('|---|---:|---|---:|---|---:|')
    first = ['hand', 'wide', 'nearest', 'joint', 'replicate', 'permuted', 'scramble', 'proxy']
    rest = sorted(set(scores(3)) - set(first) - {'learned'})
    for name in first + rest:
        for slots in (3, 1):
            paired = summary['panel'][str(slots)]['comparisons']['learned']
            q = paired[name]
            lo,hi = q['family_interval']
            print(f"| `{name}` | {slots} | {q['wins']}, {q['losses']}, {q['ties']} | "
                  f"{q['paired']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {q['sign_flip']:.4f} |")
    print()
    print('## Paired differences by family')
    print()
    print('Each row averages 24 parents with up to three submissions per method.')
    print('The units are percentage points saved relative to each parent’s own source.')
    print()
    print('| Family | Learned vs hand | Learned vs wide | Replication vs hand |')
    print('|---|---:|---:|---:|')
    pairs = summary['panel']['3']['comparisons']
    differences = [pairs[a][b]['family_delta'] for a,b in
                   [('learned', 'hand'), ('learned', 'wide'), ('replicate', 'hand')]]
    for name in differences[0]:
        print(f'| `{name}` | ' + ' | '.join(f'{d[name]:+.3f}' for d in differences) + ' |')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    print_tables(p.parse_args().results)
