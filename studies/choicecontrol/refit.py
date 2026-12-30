"""Regenerate the released fits and check their exact numerical identities.

The default refits the elected writer. Add --variants for the other
intervention weights, --diagnostics for all held-family predictions,
--aggregate for the older program model or --map for a complete repeat
of the training measurements. Use a fresh work directory.
"""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from domain import HERE, checked, raw, sha


RELEASE = HERE/'results'


def run(script, *args, output=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    cmd = [sys.executable, '-u', str(HERE/script), *map(str, args)]
    print('Running', script, flush=True)
    subprocess.run(cmd, check=True, stdout=output, env=env)


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def without_time(history):
    if isinstance(history, list):
        return [without_time(q) for q in history]
    if isinstance(history, dict):
        return {k:without_time(v) for k, v in history.items() if k != 'cpu'}
    return history


def compare_fits(scratch, names, seal):
    checks = {}
    for name in sorted(names):
        expected = seal['models'][name]
        folder = scratch/'models'/name
        for parent in (RELEASE/'models'/name, folder):
            checked(sha((parent/'price.npz').read_bytes()) == expected,
                    'weight bytes differed for ' + name)
        actual = without_time(read(folder/'training.json'))
        reference = without_time(read(RELEASE/'models'/name/'training.json'))
        checked(raw(actual) == raw(reference), 'training losses differed for ' + name)
        checks[name] = dict(weight=expected, training_without_cpu=sha(raw(actual)))
    return checks


def refit_interventions(scratch, seal, variants):
    names = {seal['recipes']['learned']['model']}
    if variants:
        names.update(k for k in seal['models'] if k.startswith(('query-', 'pair-')))
    batches = defaultdict(list)
    for name in sorted(names):
        prefix, recipe = name.split('-', 1)
        kind, seed = recipe.rsplit('-', 1)
        batches[prefix, seed].append(kind)
    for (prefix, seed), kinds in batches.items():
        script = {'pair':'fit_pairs.py', 'query':'fit_opportunity.py'}[prefix]
        run(script, RELEASE/'interventions.json.gz', scratch/'models',
            '--seed', seed, '--kinds', *kinds)
    return names


def diagnostic(scratch):
    ledger = RELEASE/'interventions.json.gz'
    teacher = scratch/'teacher.json'
    run('teacher_audit.py', ledger, '--out', teacher)
    checked(teacher.read_bytes() == (RELEASE/'teacher.json').read_bytes(), 'teacher diagnostic')
    record = {'teacher':sha(teacher.read_bytes())}
    for name, script, destination, timing in (
            ('validation.json', 'fit_pairs.py', 'diagnostics.json', 'fit_cpu'),
            ('query-validation.json', 'fit_opportunity.py', 'query-validation.json', 'cpu')):
        ref = read(RELEASE/name)
        root = scratch/Path(name).stem
        kinds = sorted(ref[timing])
        run(script, ledger, root, '--diagnostic', '--seed', ref['seed'],
            '--epochs', ref['epochs'], '--kinds', *kinds)
        repeated = read(root/destination)
        checked(kinds == sorted(repeated.pop(timing)), 'missing validation method')
        ref.pop(timing)
        checked(raw(ref) == raw(repeated), 'validation changed in ' + name)
        record[name] = sha(raw(repeated))
    decisions = scratch/'query-decisions.json'
    with decisions.open('xb') as out:
        run('query_replay.py', RELEASE, '--folds', scratch/'query-validation'/'folds', output=out)
    checked(decisions.read_bytes() == (RELEASE/'query-decisions.json').read_bytes(),
            'fold predictions or query decisions changed')
    record[decisions.name] = sha(decisions.read_bytes())
    return record


def refit_aggregate(scratch, seal, remap):
    source = RELEASE/'labels.json.gz'
    before = read(source)
    features, shards = [], []
    for part, cfg in enumerate(before['headers']):
        bank = scratch/f'fit-{part}.db'
        rows = scratch/f'features-{part}.db'
        if remap:
            run('supervision.py', bank, '--part', part, '--shards', cfg['shards'],
                '--batch', cfg['batch'], '--count', cfg['count'])
        else:
            run('labels.py', source, bank, '--restore', part)
        run('archive.py', bank, rows)
        shards.append(bank)
        features.append(rows)
    if remap:
        export = scratch/'labels.json.gz'
        run('labels.py', export, *shards)
        after = read(export)
        for ledger in (before, after):
            for field in ('construction', 'mapping'):
                ledger['totals'].pop(field)
        checked(raw(before) == raw(after), 'changed aggregate references or measurements')
    name = seal['recipes']['aggregate']['model']
    kind, seed = name.rsplit('-', 1)
    run('fit.py', scratch/'models', *features, '--seed', seed, '--kinds', kind)
    return name


def verify(a):
    scratch = a.destination
    scratch.mkdir(parents=True, exist_ok=False)
    seal = read(RELEASE/'lock.json')
    evidence = read(RELEASE/'training.json')
    data = {}
    for name, pair in evidence['inputs'].items():
        blob = (RELEASE/name).read_bytes()
        data[name] = sha(gzip.decompress(blob))
        checked(pair['compressed'] == sha(blob) and pair['raw'] == data[name], 'label digest')
    report = dict(protocol=sha(raw(seal)), inputs=data)
    names = refit_interventions(scratch, seal, a.variants)
    if a.diagnostics:
        report['diagnostics'] = diagnostic(scratch)
    if a.map:
        run('counter_teacher.py', RELEASE/'interventions.json.gz', '--verify', '--map')
    if a.aggregate or a.map:
        names.add(refit_aggregate(scratch, seal, a.map))
    if a.map:
        report['repeated_maps'] = dict(
            aggregate=evidence['label_cpu_and_counts']['labels'],
            paired=evidence['intervention_cpu_and_counts']['graphs'])
    if (a.aggregate or a.map) and a.variants:
        checked(names == set(seal['models']), 'incomplete refit')
    report['fits'] = compare_fits(scratch, names, seal)
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    (scratch/'refit.json').write_text(text)
    print(text, end='')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path, help='new directory for all reconstructed products')
    p.add_argument('--variants', action='store_true')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--aggregate', action='store_true')
    p.add_argument('--map', action='store_true')
    verify(p.parse_args())
