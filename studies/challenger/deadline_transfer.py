"""Evaluate target-clock conditioning on complete, frozen transfer tables.

Use isolated measured delays at eleven acceptance thresholds. No new maps
or feedback cross between budgets or targets. For each target, refit exact
fixed portfolios on the separate 32 fitting sources only.
"""
import argparse
from collections import defaultdict
import gc
from pathlib import Path

from assignment import predictors, TARGETS
from ballot import Jurors, nominations, reported
from cohort import sha, raw, require, cpu, torch, np, read, library
from complete_panels import build_panel, read_table, write_table
from comparison import paired
from deadlines import credit, subsets, altered, LIMITS
from basis_control import SLOTS


METHODS = ('joint', 'policy', 'linear', 'kernel', 'aig', 'aligned_joint', 'aligned_policy',
           'scramble', 'blend', 'size', 'cover')


def scores(r, limit):
    return credit([reported(r['metrics'][h]) for h in r['history']], limit)


def fixed(training, limit, budget):
    require(len(training) == 32, 'incomplete fitting data')
    groups = defaultdict(list)
    for j, r in enumerate(training):
        groups['all'].append(j)
        groups[str(r['width'])].append(j)
    choices = subsets(budget)
    values = np.asarray([np.array(scores(row, limit))[choices].max(1) for row in training])
    output = {}
    for group, ids in groups.items():
        means = values[ids].mean(0)
        best = int(means.argmax())
        output[group] = dict(slots=choices[best].tolist(), mean=float(means[best]), parents=len(ids))
    return output


def submit(voter, order, limit, observe, hybrid):
    first = {h:j for j, h in reversed(list(enumerate(order)))}
    def convert(ids):
        return [first[voter.keys[i]] for i in ids]
    simple = voter.static([])
    offers = {name:convert(simple[name]) for name in ('hardware', 'small')}
    offers['prior'] = [0, 1, 2]
    if hybrid:
        offers['basis_first'] = list(SLOTS)
    for name in METHODS:
        predictor = altered(voter.pred[name], limit)
        offers[name] = convert(nominations(predictor, voter.kernel, voter.all))
        prior = []
        for _ in range(3):
            idx, _ = predictor.choose(voter.kernel, prior, voter.all)
            area, delay = reported(observe(voter.keys[idx]))
            prior.append((idx, (area, 2.*delay/limit)))
        offers[name+'_adapt'] = convert([i for i, _ in prior])
        require(offers[name][0] == offers[name+'_adapt'][0], 'feedback before first action')
    return offers


def trial(panel, spec, row, assignment, lib, nets, tables):
    field = build_panel(panel, spec, lib)
    require(spec['digest'] == row['parent'] == assignment['parent']
            and field.seal() == row['panel'] == assignment['panel']
            and [h for _, h in field.history] == row['history'], 'changed panel')
    voter = Jurors.explore(field, nets)
    result = dict(i=row['i'], parent=row['parent'], panel=row['panel'], offers=[])
    for j, limit in enumerate(LIMITS):
        chosen = submit(voter, row['history'], limit, row['metrics'].__getitem__, panel == 'hybrid')
        if limit == 2.:
            for name, ids in chosen.items():
                if name in assignment['slots']:
                    require(ids == assignment['slots'][name], '2 ns decision drift')
        schemes = {}
        for budget in (1, 3):
            table = tables[j][str(budget)]
            default = table['all']
            same = table.get(str(row['width']), default)
            schemes[str(budget)] = dict(fit_all=default['slots'], fit_width=same['slots'])
        result['offers'].append(dict(limit=limit, choices=chosen, fixed=schemes))
    return result


def portfolio(trial, budget):
    selected = {name:ids[:budget] for name, ids in trial['choices'].items()}
    return dict(selected, **trial['fixed'][str(budget)])


def summarize(rows, actions, budget, target):
    due = np.asarray([[scores(r, t) for t in LIMITS] for r in rows])
    possible = due.max(2) > 0
    chosen = [[portfolio(t, budget) for t in r['offers']] for r in actions]
    budgets = {}
    locked = {}
    baseline = LIMITS.index(2.)
    for name in chosen[0][0]:
        slots = np.asarray([[off[name] for off in by_limit] for by_limit in chosen])
        require(slots.shape == (len(rows), len(LIMITS), budget), 'bad timing budget')
        budgets[name] = np.take_along_axis(due, slots, axis=2).max(2)
        locked[name] = np.take_along_axis(due, slots[:, baseline:baseline+1], axis=2).max(2)
    summary = {}
    for name, scores_by_limit in budgets.items():
        timely = scores_by_limit > 0
        hits = scores_by_limit.mean(1)
        missed = possible & ~timely
        summary[name] = dict(credit=float(hits.mean()),
            timely=int(timely.sum()), avoidable_misses=int(missed.sum()),
            area_loss=float(np.where(timely, 100.-scores_by_limit, 0.).mean()),
            by_limit=scores_by_limit.mean(0).tolist(), feasible_by_limit=timely.sum(0).tolist(),
            target_minus_this=paired(budgets[target].mean(1), hits),
            locked=float(locked[name].mean()), repricing=paired(hits, locked[name].mean(1)))
    comparisons = {k:paired(budgets[k].mean(1), budgets['aligned_'+k].mean(1))
                   for k in ('joint', 'joint_adapt', 'policy', 'policy_adapt')}
    return dict(sources=len(rows), possible=int(possible.sum()), by_limit=possible.sum(0).tolist(),
                methods=summary, aligned=comparisons)


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = cpu()
    nets, weights = predictors(args.weights, args.matched)
    bank = read(args.bank)['parts']['train']
    lib = library()
    comparison = read_table(args.panels/'assignment.json.gz')
    require(comparison['config']['weights'] == weights, 'changed predictor weights')
    cfg = dict(code=sha(Path(__file__).read_bytes()), assignment=sha(raw(comparison)), limits=LIMITS)
    studies = {}
    for panel, target in TARGETS.items():
        data = read_table(args.panels/(panel+'.json.gz'))
        require(sha(raw(data)) == comparison['config']['panels'][panel], 'different measurements')
        groups = data['groups']
        tables = [{str(k):fixed(groups['fit'], t, k) for k in (1, 3)} for t in LIMITS]
        records = []
        previous = comparison['studies'][panel]['records']
        rows = groups['transfer']
        for r, older in zip(rows, previous, strict=True):
            records.append(trial(panel, bank[r['i']], r, older, lib, nets, tables))
            if len(records) % 8 == 0:
                print(panel, len(records), round(cpu()-start, 2), flush=True)
                gc.collect()
        summary = {str(k):summarize(rows, records, k, target) for k in (1, 3)}
        studies[panel] = dict(tables=tables, records=records, summary=summary)
        for k, v in summary.items():
            for key, m in sorted(v['methods'].items(), key=lambda item:-item[1]['credit']):
                print(panel, k, key, round(m['credit'], 5), m['timely'], m['avoidable_misses'],
                      round(m['area_loss'], 5), round(m['repricing']['points'], 5))
    result = dict(config=cfg, studies=studies)
    if args.check:
        require(raw(read_table(args.out)) == raw(result), 'deadline replay changed')
    else:
        write_table(args.out, result)
    print('deadline transfer', sha(raw(result)), round(cpu()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'weights', 'matched', 'panels', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--check', action='store_true')
    run(parser.parse_args())
