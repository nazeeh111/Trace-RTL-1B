"""Freeze proposals, then measure paired width and opcode interventions.

The independent measurement command reconstructs the panels from public
synthetic specifications. It requires no estimator checkpoint or training
data beyond the named bank and the frozen choices. No measurement is used
to fill or rearrange a proposal.
"""
import argparse
from collections import Counter
import gc
from pathlib import Path
import random
import resource
import time

from assignment import predictors
from audit_split import populations
from ballot import Jurors, code as ballot_code
from cohort import Field, Site, TRANSFER, read, sha, raw, require, cpu, torch, np, library, outcome, stamp
from cohort import code as field_code
from comparison import paired
from complete_panels import read_table, write_table
from exhaust import read_tables, distances, reference
from workloads import identity, vars_


TARGET = 'joint'
WIDTHS = (12, 32)
SWAPS = {'opcode':1, 'width':2, 'both':3}
LEARNED = ('joint', 'policy', 'aig', 'kernel', 'linear', 'aligned_joint', 'aligned_policy')
ANALYTIC = ('size', 'blend', 'cover')


def sources(bank, smoke):
    pool = read(bank)['parts']['train']
    if smoke:
        candidates = [j for j, row in enumerate(pool[:3200]) if row['family'] in ('logic','arith','compare')
                      and int(row['digest'][:10], 16) % 7 == 0]
        return [(i, pool[i]) for i in candidates[39:40]]
    excluded = {pool[i]['tag'] for group in populations(pool).values() for i in group}
    take = []
    for family in TRANSFER:
        options = sorted((pool[i]['digest'], i) for i in range(2000, 2300) if pool[i]['family'] == family)
        take.extend(i for _, i in options[:8])
    tags = {pool[i]['tag'] for i in take}
    require(len(take) == len(tags) == 24 and not tags & excluded, 'sample overlap')
    return sorted((i, pool[i]) for i in take)


def sites(spec):
    rules = Site.synthetic(spec).values
    rng = random.Random('slot-factorial.1/' + spec['digest'])
    order = list(range(len(rules)))
    require(len(set(rules)) > 1, 'constant table')
    while True:
        rng.shuffle(order)
        permuted = tuple(rules[j] for j in order)
        if permuted != rules:
            break
    require(Counter(rules) == Counter(permuted) and identity(rules) == identity(permuted) == spec['tag'],
            'perturbation changed operation set')
    return order, [Site(values, w) for w in WIDTHS for values in (rules, permuted)]


def settings(pool, smoke):
    here = Path(__file__)
    return dict(code=sha(here.read_bytes()), protocol=sha(here.with_name('FACTORIAL.md').read_bytes()),
                source=sha(raw(pool)), compiler=field_code(), selector=ballot_code(), tech=stamp(),
                widths=list(WIDTHS), swaps=SWAPS, target=TARGET, smoke=smoke)


def implementation(site, lib):
    f = Field(site, lib).explore()
    history = [h for _, h in f.history]
    require(f.queries == len(history) == 60 and history[9] == reference(f), 'wrong slot panel')
    digest = sha(raw([site.w, len(site.values).bit_length()-1, list(map(vars_, site.values))]))
    return f, dict(width=site.w, digest=digest, panel=f.seal(), history=history, reference=history[9])


def propose(site, lib, models, fixed):
    field, record = implementation(site, lib)
    voter = Jurors.explore(field, models)
    first = {h:j for j, h in reversed(list(enumerate(record['history'])))}
    actions = voter.static([*LEARNED, *ANALYTIC])
    slots = {name:[first[voter.keys[j]] for j in ids] for name, ids in actions.items()}
    slots.update(prior=[0, 1, 2], fit_all=fixed['all']['cards'],
                 fit_width=fixed['sizes'].get(str(site.w), fixed['all'])['cards'])
    require(all(len(ids) == 3 and 0 <= min(ids) <= max(ids) < 60 for ids in slots.values()), 'budget')
    return dict(record, slots=slots, forecast=voter.signature())


def log(start, wall, *fields):
    print(*fields, round(cpu()-start, 3), round(time.monotonic()-wall, 2),
          resource.getrusage(0).ru_maxrss, flush=True)


def proposals(args):
    pool = sources(args.bank, args.smoke)
    models, keys = predictors(args.weights, args.matched)
    models = {k:models[k] for k in LEARNED}
    config = settings(pool, args.smoke)
    config.update(weights={k:keys[k] for k in models}, fixed=sha(args.fixed.read_bytes()))
    fixed = read_tables(args.fixed)
    lib = library()
    start, wall = cpu(), time.monotonic()
    groups = []
    for i, row in pool:
        order, cases = sites(row)
        panels = [propose(site, lib, models, fixed) for site in cases]
        require(len({p['digest'] for p in panels}) == 4, 'repeated intervention')
        groups.append(dict(i=i, parent=row['digest'], tag=row['tag'], family=row['family'],
                           permutation=order, panels=panels))
        log(start, wall, 'decided', i, len(groups))
        gc.collect()
    return dict(config=config, groups=groups)


def record(site, lib, panel, prior=None):
    field, identity_record = implementation(site, lib)
    require(all(panel[k] == v for k, v in identity_record.items()), 'changed decision panel')
    proof = dict(field.check(list(field.graph)))
    require(proof.keys() == field.graph.keys() and all(proof.values()), 'incomplete function checks')
    metrics = outcome(field.graph) if prior is None else prior['metrics']
    require(metrics.keys() == proof.keys() and
            all(v.get('area', 0) > 0 and -100 < v['slack'] < 2 and len(v['net']) == 64
                for v in metrics.values()), 'missing maps')
    result = dict(proof=proof, metrics=metrics, digest=panel['digest'])
    if prior is not None:
        require(prior == result, 'changed verification')
    return result


def contrasts(plan, observed):
    values = []
    for group, cells in zip(plan['groups'], observed, strict=True):
        rows = [dict(panel, **obs) for panel, obs in zip(group['panels'], cells, strict=True)]
        values.append([distances(r) for r in rows])
    rewards = np.array(values)
    require(rewards.shape == (len(observed), 4, 60), 'cell dimensions')
    methods = sorted(plan['groups'][0]['panels'][0]['slots'])
    labels = {'own':0, **SWAPS}
    cards = {name:np.array([[p['slots'][name] for p in g['panels']] for g in plan['groups']])
             for name in methods}
    # Compute a per-source average before pairing or resampling. The four
    # cells sharing a command multiset are one unit.
    summary = {}
    for budget in (1, 3):
        assigned, utility = {}, {}
        for name, ids in cards.items():
            assigned[name], utility[name] = {}, {}
            for label, change in labels.items():
                positions = ids[:, np.arange(4) ^ change, :budget]
                assigned[name][label] = np.sort(positions, axis=2)
                utility[name][label] = np.take_along_axis(rewards, positions, axis=2).max(2)
        target = utility[TARGET]['own'].mean(1)
        stats = {}
        for name, values in utility.items():
            own = values['own'].mean(1)
            contrasts_by_axis = {}
            for label in SWAPS:
                other = values[label].mean(1)
                moved = (assigned[name]['own'] != assigned[name][label]).any(2)
                effect = paired(own, other)
                if name in ('fit_all', 'prior') or (name == 'fit_width' and label == 'opcode'):
                    require(not moved.any() and abs(effect['points']) < 1.e-9, 'fixed rule drift')
                difference = own - other
                target_effect = target - utility[TARGET][label].mean(1)
                contrasts_by_axis[label] = dict(donor=float(other.mean()), changed=int(moved.sum()),
                     own_minus_donor=effect, target_effect_minus_this=paired(target_effect, difference))
            stats[name] = dict(gain=float(own.mean()), by_cell=values['own'].mean(0).tolist(),
                               improved=int((values['own'] > 0).sum()), swaps=contrasts_by_axis,
                               target_minus_this=paired(target, own))
        summary[str(budget)] = stats
    optimum = rewards.max(2).mean(1)
    common = {}
    for name, change in SWAPS.items():
        joint = .5*(rewards + rewards[:, np.arange(4)^change, :])
        shared = joint.max(2).mean(1)
        common[name] = dict(best_shared=float(shared.mean()), opportunity=paired(optimum, shared))
    return dict(units=len(observed), cells=4*len(observed), budgets=summary,
                best_per_cell=float(optimum.mean()), one_slot=common,
                maps=sum(len(cell['metrics']) for cells in observed for cell in cells))


def collect(args, plan, replay=None):
    pool = sources(args.bank, args.smoke)
    require(all(plan['config'][k] == v for k, v in settings(pool, args.smoke).items()), 'different study')
    seal = sha(raw(plan))
    print('committed decisions', seal, flush=True)
    if replay is None:
        args.output.mkdir(parents=True, exist_ok=True)
    else:
        require(replay['commitment'] == seal and replay['proposals'] == plan, 'decision mismatch')
    lib = library()
    start, wall = cpu(), time.monotonic()
    observed = []
    for j, ((i, row), group) in enumerate(zip(pool, plan['groups'], strict=True)):
        order, cases = sites(row)
        require(group['i'] == i and group['parent'] == row['digest'] and order == group['permutation'],
                'intervention changed')
        cells = []
        for pos, (site, panel) in enumerate(zip(cases, group['panels'], strict=True)):
            if replay is not None:
                obs = record(site, lib, panel, replay['observations'][j][pos])
            else:
                file = args.output/f'{i}-{pos}.json.gz'
                if file.exists():
                    prior = read_table(file)
                    require(prior['commitment'] == seal and prior['item']['digest'] == panel['digest'],
                            'different proposal file')
                    obs = prior['item']
                else:
                    obs = record(site, lib, panel)
                    write_table(file, dict(commitment=seal, item=obs))
            cells.append(obs)
            log(start, wall, 'checked', i, pos, len(obs['metrics']))
            gc.collect()
        observed.append(cells)
    summary = contrasts(plan, observed)
    result = dict(commitment=seal, proposals=plan, observations=observed, summary=summary)
    if replay is not None:
        require(raw(replay) == raw(result), 'factorial replay drift')
    else:
        write_table(args.output/'factorial.json.gz', result)
    for k, methods in summary['budgets'].items():
        for name, v in methods.items():
            print(k, name, round(v['gain'], 5),
                  *(round(x['own_minus_donor']['points'], 5) for x in v['swaps'].values()))
    print('factorial', summary['maps'], sha(raw(result)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest='task', required=True)
    for name in ('propose', 'measure', 'replay'):
        q = tasks.add_parser(name)
        q.add_argument('bank', type=Path)
        if name != 'measure':
            for key in ('weights', 'matched', 'fixed'):
                q.add_argument(key, type=Path)
        q.add_argument('choices', type=Path)
        if name == 'measure':
            q.add_argument('output', type=Path)
        q.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.task == 'propose':
        decisions = proposals(a)
        write_table(a.choices, decisions)
        print('commitment', sha(raw(decisions)), flush=True)
    elif a.task == 'measure':
        collect(a, read_table(a.choices))
    else:
        collect(a, proposals(a), read_table(a.choices))


if __name__ == '__main__':
    main()
