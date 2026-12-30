"""Reproduce every real fit and pair shuffled labels with the same RNG stream.

Only the synthetic fit and tuning partitions are opened. The aligned
controls stay outside the deployment directory. The independent control
at seed 5171 must reproduce the existing shuffled checkpoint exactly.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import joint_error
import surrogate
from potential_cost import load, signature, sha, raw, torch, np, require, cpu
from surrogate import reshape, evaluate, store, tensors


SEEDS = (5171, 6513, 3571)
GROUPS = ('joint', 'policy')


def inputs(bank, scratch):
    args = SimpleNamespace(book=bank, train=scratch/'train.sqlite', dev=scratch/'dev.sqlite',
        cache=scratch/'cache.sqlite', limit=160, dev_limit=36, legacy=[])
    fit, dev = load(args)
    require(len(fit) == 160 and len(dev) == 36, 'fitting population')
    require(all(len(row.y) == 12 for row in fit), 'balanced fitting panels')
    require(all(len(row.y) == 18 for row in dev), 'balanced tuning panels')
    return fit, dev


def relabel(group, seed, fit):
    """Preserve each panel's empirical joint label distribution."""
    if group == 'joint':
        # joint_error.fit historically seeded the default stream with seed+1
        # before this loop. Draw exactly those permutations in isolation.
        rng = torch.Generator().manual_seed(seed + 1)
        orders = [torch.randperm(len(r.y), generator=rng).tolist() for r in fit]
    else:
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(len(r.y)).tolist() for r in fit]
    require(all(sorted(v) == list(range(12)) for v in orders), 'permutation')
    altered = [replace(row, y=row.y[order]) for row, order in zip(fit, orders, strict=True)]
    return altered, sha(raw(orders))


def fit_one(group, cfg, arch, rows, dev):
    """The caller handles label order, so the trainer receives shuffle=False."""
    settings = SimpleNamespace(**dict(cfg, **arch, shuffle=False))
    validation = reshape(dev)
    if group == 'joint':
        net, choice = joint_error.fit(settings, rows, dev, cfg['seed'])
    else:
        net, choice = surrogate.fit_net(settings, rows, reshape(rows), validation)
    stream = sha(torch.get_rng_state().numpy().tobytes())
    before = evaluate(net, validation)
    net.adjust = torch.tensor(before['normalized']).clamp(.65, 1.8)
    return net.eval(), choice, stream


def same_state(net, path, choice):
    meta, state = tensors(path)
    current = net.state_dict()
    require(state.keys() == current.keys() and
            all(torch.equal(value, state[k]) for k, value in current.items()), 'different tensors')
    require(choice == meta['data']['choice'], 'epoch selection changed')


def train(bank, scratch, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = cpu()
    require(not output.exists() or not any(output.iterdir()), 'use an empty control directory')
    output.mkdir(parents=True, exist_ok=True)
    fit, dev = inputs(bank, scratch)
    training = dict(fit=signature(fit), dev=signature(dev))
    engine = sha(Path(__file__).read_bytes())
    records = []
    for group in GROUPS:
        for seed in SEEDS:
            source = scratch/'final'/f'{group}-{seed}.safetensors'
            meta, _ = tensors(source)
            config = meta['data']['config']
            require(not config['shuffle'] and config['seed'] == seed and
                    all(config[k] == h for k, h in training.items()), 'wrong original training set')
            module = joint_error if group == 'joint' else surrogate
            require(meta['engine'] == module.code(), 'different trainer')
            original, choice, rng = fit_one(group, config, meta['cfg'], fit, dev)
            same_state(original, source, choice)
            changed, permutation = relabel(group, seed, fit)
            negative, other, rng2 = fit_one(group, config, meta['cfg'], changed, dev)
            require(rng == rng2, 'different training random stream')
            require(not all(torch.equal(v, negative.state_dict()[k])
                    for k, v in original.state_dict().items()), 'empty intervention')
            treatment = dict(source=sha(source.read_bytes()), stream=rng,
                             ordering=permutation, implementation=engine)
            if group == 'policy' and seed == SEEDS[0]:
                target = scratch/'final'/'shuffle.safetensors'
                same_state(negative, target, other)
            else:
                target = output/f'aligned-{group}-{seed}.safetensors'
                data = dict(config=dict(config, shuffle=True), choice=other, intervention=treatment)
                store(target, negative.state_dict(), dict(engine=meta['engine'], type=meta['type'],
                                                          cfg=meta['cfg'], data=data))
                same_state(negative, target, other)
            record = dict(**treatment, group=group, seed=seed, control=target.name,
                          digest=sha(target.read_bytes()), real_epoch=choice['epoch'],
                          shuffled_epoch=other['epoch'])
            records.append(record)
            print('verified pair', group, seed, record['digest'], round(cpu()-start, 3), flush=True)
    result = dict(training=training, records=records)
    (output/'alignment.json').write_bytes(raw(result) + b'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'scratch', 'output'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    train(a.bank, a.scratch, a.output)
