"""Re-run isolated mapping one graph per ABC, Yosys and STA invocation.

Rebuild all primary adaptive joint choices and the conventional reference.
Also retry the recorded graph closest to the timing boundary on every
source, including the sparse fit, tuning and dense fitting partitions.
These checks use no alternate ranking and cannot change any nomination.
"""
import argparse
import gc
from pathlib import Path
import time

from cohort import sha, raw, require, stamp, library, Field, Site, parents, outcome, cpu, torch
from complete_panels import read_table, write_table
from exhaust import reference
from ledger import DATASETS, validate


def chosen(group, row, ref):
    margin = min(row['metrics'], key=lambda h:(abs(row['metrics'][h]['slack']), h))
    ids = [margin]
    if group == 'transfer':
        ids.extend([ref, *row['nominated']['joint_adapt']])
    return list(dict.fromkeys(ids))


def retry(group, i, spec, previous, lib):
    field = Field(Site.synthetic(spec), lib).explore()
    require(i == previous['i'] and spec['digest'] == previous['parent']
            and field.seal() == previous['panel'], 'archive changed')
    ref = reference(field)
    keys = chosen(group, previous, ref)
    proof = dict(field.check(keys))
    require(proof.keys() == set(keys) and all(proof.values()), 'missing proof')
    metrics = {}
    for h in keys:
        g = field.graph[h]
        require(sha(g.binary()) == h, 'different graph')
        call = outcome({h:g})[h]
        require(call.get('area', 0) > 0 and -100 < call['slack'] < 2 and len(call['net']) == 64,
                'singleton mapping failed')
        metrics[h] = call
    return dict(i=i, parent=spec['digest'], panel=field.seal(), reference=ref,
                proof=proof, metrics=metrics)


def run(args):
    torch.set_num_threads(1)
    data = read_table(args.ledger)
    lib = library()
    config = dict(ledger=sha(raw(data)), tech=stamp(), code=sha(Path(__file__).read_bytes()))
    args.output.mkdir(parents=True, exist_ok=True)
    records = {}
    total = 0
    mismatches = []
    start, wall = cpu(), time.monotonic()
    for name, (part, start_idx, stop_idx) in DATASETS.items():
        pool = parents(args.bank, part)
        dataset = data['datasets'][name]
        validate(name, dataset['config'], pool)
        group = records[name] = []
        for (i, spec), previous in zip(pool[start_idx:stop_idx], dataset['records'], strict=True):
            file = args.output/f'{name}-{i}.json.gz'
            if file.exists():
                old = read_table(file)
                require(old['config'] == config and old['record']['parent'] == spec['digest'],
                        'different singleton run')
                observation = old['record']
            else:
                observation = retry(name, i, spec, previous, lib)
                write_table(file, dict(config=config, record=observation))
            for h, v in observation['metrics'].items():
                total += 1
                if previous['metrics'][h] != v:
                    mismatches.append([name, i, h])
            group.append(observation)
            if len(group) % 8 == 0 or len(group) == stop_idx-start_idx:
                print(name, len(group), total, len(mismatches), round(cpu()-start, 3),
                      round(time.monotonic()-wall, 2), flush=True)
                gc.collect()
    result = dict(config=config, groups=records, measurements=total, mismatches=mismatches)
    write_table(args.output/'singletons.json.gz', result)
    print('singleton checks', total, 'differences', len(mismatches), sha(raw(result)), flush=True)
    require(not mismatches, 'singleton results differ from original mapping')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'ledger', 'output'):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
