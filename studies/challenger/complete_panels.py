"""Complete synthetic 60-slot panels without supplying new labels to a model.

The source labels are the sealed three-attempt study and dense fitting
table. Complete the original and hybrid panels in separate invocations.
Replay checks every graph and BDD again, reusing archived implementation
observations instead of calling the toolchain.
"""
import argparse
import gc
import gzip
import json
from pathlib import Path
import resource
import time

from cohort import Field, Site, parents, sha, raw, require, cpu, library, outcome, stamp, torch
from variants import Alternative, code as constructors
from hybrid_trial import sample, code as hybrid_code
from ledger import validate
from exhaust import reference


def read_table(file):
    return json.loads(gzip.decompress(file.read_bytes()))


def write_table(file, data):
    content = raw(data)
    if file.exists():
        require(gzip.decompress(file.read_bytes()) == content, 'existing file differs')
        return
    tmp = file.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(content, mtime=0))
    tmp.replace(file)


def dependencies(args):
    ledger = read_table(args.ledger)
    fixed = ledger['datasets']['fixed']
    train = parents(args.bank, 'fit')
    validate('fixed', fixed['config'], train)
    if args.panel == 'original':
        test = parents(args.bank, 'transfer')
        observed = ledger['datasets']['transfer']
        validate('transfer', observed['config'], test)
    else:
        require(args.hybrid, 'supply the frozen hybrid observations')
        test = sample(args.bank)
        observed = read_table(args.hybrid)
        cfg = observed['config']
        require(cfg['code'] == hybrid_code() and not cfg['smoke'] and cfg['tech'] == stamp()
                and cfg['sample'] == [i for i, _ in test] and cfg['sources'] == sha(raw(test)),
                'hybrid sample changed')
    data = {'fit': (train[160:192], fixed), 'transfer': (test, observed)}
    source = []
    for split, (specs, previous) in data.items():
        for (i, row), r in zip(specs, previous['records'], strict=True):
            require(r['i'] == i and row['digest'] == r['parent'] and
                    r['proof'].keys() == r['metrics'].keys(), 'source or previous checks')
            source.append((split, row['tag']))
    require(len({tag for _, tag in source}) == len(source), 'reused semantic tag')
    config = dict(panel=args.panel, code=sha(Path(__file__).read_bytes()),
                  constructors=constructors(), tech=stamp(), sources=sha(raw(source)),
                  fitting=sha(raw(fixed)), transfer=sha(raw(observed)))
    return data, config


def build_panel(panel, row, lib):
    site = Site.synthetic(row)
    field = Field(site, lib) if panel == 'original' else Alternative(site, lib, 'hybrid')
    field.explore()
    require(field.queries == len(field.history) == 60 and
            all(sha(g.binary()) == h for h, g in field.graph.items()), 'bad graph identity')
    return field


def measure(panel, split, i, row, observed, lib, replay):
    field = build_panel(panel, row, lib)
    if panel == 'original':
        require(observed['panel'] == field.seal() and observed['metrics'].keys() <= field.graph.keys(),
                'different original panel')
    elif split == 'transfer':
        require(observed['panels'][panel]['seal'] == field.seal(), 'different hybrid panel')
    else:
        # The only earlier dense study used the original panel.
        baseline = build_panel('original', row, lib)
        require(observed['panel'] == baseline.seal()
                and baseline.graph.keys() == observed['metrics'].keys()
                and raw(baseline.history[:20]) == raw(field.history[:20]), 'different donors')
    history = [h for _, h in field.history]
    ref = reference(field)
    require(ref == history[9] and ref in observed['metrics'], 'reference changed')
    proof = dict(field.check(list(field.graph)))
    require(proof.keys() == field.graph.keys() and all(proof.values()), 'missing BDD')
    reuse = {h:observed['metrics'][h] for h in field.graph if h in observed['metrics']}
    if replay is None:
        calls = outcome(field.graph, cache=reuse)
    else:
        calls = replay['metrics']
    require(calls.keys() == proof.keys() and all(calls[h] == v for h, v in reuse.items()),
            'overlap or measurement disagreement')
    require(all(v.get('area', 0) > 0 and -100 < v['slack'] < 2 and len(v['net']) == 64
                for v in calls.values()), 'invalid implementation')
    result = dict(i=i, parent=row['digest'], family=row['family'], width=row['width'],
                  metrics=calls, proof=proof, reference=ref, reused=len(reuse), history=history,
                  panel=field.seal())
    if replay is not None:
        require(replay == result, 'panel replay drift')
    return result


def run(args):
    torch.set_num_threads(1)
    data, config = dependencies(args)
    if args.replay:
        archive = read_table(args.replay)
        require(archive['config'] == config, 'different study')
    else:
        args.output.mkdir(parents=True, exist_ok=True)
    lib = library()
    start, wall = cpu(), time.monotonic()
    groups = {}
    for split, (specs, previous) in data.items():
        rows = groups[split] = []
        for pos, ((i, row), old) in enumerate(zip(specs, previous['records'], strict=True)):
            name = args.output / f'{args.panel}-{split}-{i}.json.gz'
            if args.replay:
                v = measure(args.panel, split, i, row, old, lib, archive['groups'][split][pos])
            elif name.exists():
                existing = read_table(name)
                require(existing['config'] == config and existing['row']['parent'] == row['digest'],
                        'different previous run')
                v = existing['row']
            else:
                v = measure(args.panel, split, i, row, old, lib, None)
                write_table(name, dict(config=config, row=v))
            rows.append(v)
            print(split, i, len(rows), len(v['metrics']), v['reused'], round(cpu()-start, 2),
                  round(time.monotonic()-wall, 2), resource.getrusage(0).ru_maxrss, flush=True)
            gc.collect()
    doc = dict(config=config, groups=groups)
    if args.replay:
        require(archive == doc, 'panel counts changed')
    else:
        write_table(args.output / f'{args.panel}.json.gz', doc)
    print('panels', sha(raw(doc)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=('original', 'hybrid'))
    for key in ('bank', 'ledger', 'output'):
        p.add_argument(key, type=Path)
    p.add_argument('--hybrid', type=Path)
    p.add_argument('--replay', type=Path)
    run(p.parse_args())
