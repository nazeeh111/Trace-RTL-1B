"""Diagnose case matching and feedback on complete implementation panels.

Replay each action before joining it to the outcome table. Only adaptive
programs can request an outcome, and only for a slot already chosen. Fit
fixed competitors on the separate 32-parent fitting table. Counterfactual
slot swaps and in-sample ceilings never enter a decision.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
from itertools import combinations
from pathlib import Path

from ballot import Forecast, Jurors, advisors, reported
from cohort import Site, sha, raw, require, cpu, torch, np, read, library, json
from comparison import paired
from complete_panels import build_panel, read_table, write_table
from dense_audit import errors
from basis_control import SLOTS
import exhaust
from matched_controls import GROUPS, SEEDS


STATIC = ('joint', 'policy', 'aig', 'kernel', 'linear', 'scramble', 'single', 'shuffle',
          'aligned_joint', 'aligned_policy', 'blend', 'size', 'cover')
ADAPTIVE = ('joint', 'policy', 'kernel', 'linear', 'scramble', 'aligned_joint', 'aligned_policy')
INTERVENTIONS = ('cap', 'zero', 'drop_area', 'drop_delay')
DRAWS, SEED = 20000, 21419
TARGETS = {'original': 'joint_adapt', 'hybrid': 'policy'}


def predictors(weights, matched):
    sources = [(group, weights/f'{group}-{seed}.safetensors')
               for group in (*GROUPS, 'scramble') for seed in SEEDS]
    sources += [(k, weights/(k+'.safetensors')) for k in ('aig', 'kernel', 'linear', 'shuffle')]
    sources.append(('single', weights/'policy-5171.safetensors'))
    log = json.loads((matched/'alignment.json').read_bytes())['records']
    require([(r['group'], r['seed']) for r in log] ==
            [(group, seed) for group in GROUPS for seed in SEEDS], 'pair alignment')
    for r in log:
        group, seed = r['group'], r['seed']
        expected = ('shuffle' if group == 'policy' and seed == SEEDS[0]
                    else f'aligned-{group}-{seed}') + '.safetensors'
        require(r['control'] == expected, 'unexpected control filename')
        file = (weights if expected == 'shuffle.safetensors' else matched)/expected
        require(r['digest'] == sha(file.read_bytes()) and
                r['source'] == sha((weights/f'{group}-{seed}.safetensors').read_bytes()),
                'pair weights differ')
        sources.append(('aligned_' + group, file))
    return advisors(sources)


@dataclass
class Feedback:
    predictor: object
    mode: str

    def conditional(self, kernel, past):
        """Change innovations without changing the true achieved area cap."""
        require(self.mode in INTERVENTIONS, 'unknown feedback treatment')
        if self.mode == 'cap':
            return self.predictor
        use_area = self.mode == 'drop_delay'
        use_delay = self.mode == 'drop_area'
        observations = []
        for i, value in past:
            if value is not None:
                a, d = np.exp(self.predictor.mean[i])
                value = (value[0] if use_area else a, value[1] if use_delay else d)
            observations.append((i, value))
        return self.predictor.conditional(kernel, observations)

    choose = Forecast.choose


def select(voter, predictor, observe):
    past = []
    for _ in range(3):
        i, _ = predictor.choose(voter.kernel, past, voter.all)
        require(i not in [j for j, _ in past], 'duplicate adaptive choice')
        past.append((i, reported(observe(voter.keys[i]))))
    return [i for i, _ in past]


def proposals(field, voter, observe, tables):
    order = [h for _, h in field.history]
    first = {h:i for i, h in reversed(list(enumerate(order)))}
    fixed = voter.static(STATIC)
    nominated = dict(fixed)
    for name in ADAPTIVE:
        nominated[name+'_adapt'] = select(voter, voter.pred[name], observe)
    for mode in INTERVENTIONS:
        model = Feedback(voter.pred['joint'], mode)
        nominated['joint_'+mode] = select(voter, model, observe)
        require(nominated['joint_'+mode][0] == nominated['joint'][0], 'different first slot')
    slots = {name:[first[voter.keys[i]] for i in ids] for name, ids in nominated.items()}
    # These are explicit constructor slots even on a panel containing aliases.
    slots['prior'] = [0, 1, 2]
    if getattr(field, 'family', None) == 'hybrid':
        slots['basis_first'] = list(SLOTS)
    slots['fit_all'] = tables['all']['cards']
    slots['fit_width'] = tables['sizes'].get(str(field.w), tables['all'])['cards']
    require(all(len(v) == 3 and all(0 <= s < 60 for s in v) for v in slots.values()), 'slot budget')
    for name in ADAPTIVE:
        require(slots[name][0] == slots[name+'_adapt'][0], 'feedback before measurement')
    return slots, sorted([*fixed, 'fit_all', 'fit_width'] +
                          (['basis_first'] if 'basis_first' in slots else []))


def replay(panel, spec, lib, nets, tables, row, observed):
    field = build_panel(panel, spec, lib)
    require(field.seal() == row['panel'] and row['history'] == [h for _, h in field.history]
            and field.graph.keys() == row['metrics'].keys() and
            spec['digest'] == row['parent'] == observed['parent'], 'wrong source')
    voter = Jurors.explore(field, nets)
    slots, static = proposals(field, voter, row['metrics'].__getitem__, tables)
    for name, ids in slots.items():
        old = name
        if panel == 'original' and name in ('fit_all', 'fit_width'):
            old = {'fit_all':'fixed', 'fit_width':'per_width'}[name]
        if old in observed['nominated']:
            require([row['history'][j] for j in ids] == observed['nominated'][old],
                    'original actions changed for ' + old)
    y = np.array([reported(row['metrics'][h]) for h in voter.keys])
    # All distinct graphs, including the two reports used by the earlier
    # dense diagnostic. No reports are used by these initial forecasts.
    losses = {name:errors(y, voter.pred[name], 0) for name in STATIC}
    record = dict(i=row['i'], parent=row['parent'], panel=row['panel'], slots=slots,
                  forecast=voter.signature(), errors=losses)
    return record, static


def partitions(rows, fields):
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[tuple(r[k] for k in fields)].append(i)
    return [np.array(group, dtype=np.int32) for group in by.values()]


def rearrange(n, blocks):
    """Shared Monte Carlo assignments, with exact expectations computed separately."""
    generator = np.random.default_rng(SEED)
    swaps = np.empty((DRAWS, n), dtype=np.int32)
    for group in blocks:
        order = generator.random((DRAWS, len(group))).argsort(axis=1)
        swaps[:, group] = group[order]
    return swaps


def matching(scores, cards, blocks, swaps):
    # matrix[i,j] applies source j's slots to source i, *not* j's measured scores.
    matrix = scores[:, cards].max(2)
    n = len(scores)
    own = matrix.diagonal()
    expected = np.zeros(n)
    for b in blocks:
        expected[b] = matrix[np.ix_(b, b)].mean(1)
    tail = 0
    for start in range(0, len(swaps), 512):
        group = swaps[start:start+512]
        draw = matrix[np.arange(n), group].mean(1)
        tail += int((draw >= own.mean() - 1.e-9).sum())
    return dict(mean=float(own.mean()), permuted=float(expected.mean()),
                advantage=float((own-expected).mean()), tail=tail,
                p=(tail+1)/(len(swaps)+1))


def ceilings(scores, budget):
    options = np.asarray(list(combinations(range(60), budget)))
    means = np.zeros(len(options))
    for row in scores:
        means += row[options].max(1)
    means /= len(scores)
    best = int(means.argmax())
    return dict(options=len(options), uniform=float(means.mean()),
                best_fixed=float(means[best]), best_fixed_slots=options[best].tolist(),
                full_panel=float(scores.max(1).mean()))


def summarize(rows, decisions, static, target):
    scores = np.asarray([exhaust.distances(r) for r in rows])
    require(scores.shape == (len(rows), 60), 'all slots measured')
    keys = sorted(decisions[0]['slots'])
    slots = {k:np.asarray([r['slots'][k] for r in decisions]) for k in keys}
    indices = np.arange(len(rows))[:, None]
    loss_keys = decisions[0]['errors']['joint'].keys()
    errors_by_method = {name:{k:float(np.mean([r['errors'][name][k] for r in decisions]))
                              for k in loss_keys} for name in STATIC}
    outputs = {}
    for budget in (1, 3):
        selected = {k:v[:, :budget] for k, v in slots.items()}
        results = {k:scores[indices, ids].max(1) for k, ids in selected.items()}
        methods = {}
        for k, values in results.items():
            methods[k] = dict(mean=float(values.mean()), improved=int((values > 0).sum()),
                              optimal=int((np.abs(scores.max(1)-values) < 1.e-9).sum()),
                              target_minus_this=paired(results[target], values))
        comparisons = {}
        for name in GROUPS:
            for suffix in ('', '_adapt'):
                real = name + suffix
                comparisons[real] = paired(results[real], results['aligned_'+real])
        feedback = {name:paired(results['joint_adapt'], results[name])
                    for name in ('joint', *('joint_'+mode for mode in INTERVENTIONS))}
        exchange = {}
        for fields in (('width',), ('width', 'family')):
            blocks = partitions(rows, fields)
            swaps = rearrange(len(rows), blocks)
            tested = {k:matching(scores, selected[k], blocks, swaps) for k in static}
            for k in ('prior', 'fit_all', 'fit_width'):
                require(abs(tested[k]['advantage']) < 1.e-9 and tested[k]['tail'] == DRAWS,
                        'constant rule changed under reassignment')
            exchange['_'.join(fields)] = dict(block_sizes=[len(g) for g in blocks], methods=tested)
        outputs[str(budget)] = dict(methods=methods, ceilings=ceilings(scores, budget),
                                    aligned=comparisons, feedback=feedback, matching=exchange)
    return dict(errors=errors_by_method, budgets=outputs)


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = cpu()
    nets, weights = predictors(args.weights, args.matched)
    ledger = read_table(args.ledger)
    hybrid = read_table(args.hybrid)
    bank = read(args.bank)['parts']['train']
    lib = library()
    config = dict(code=sha(Path(__file__).read_bytes()), weights=weights, seeds=SEEDS,
                  draws=DRAWS, seed=SEED, targets=TARGETS, panels={})
    studies = {}
    for panel, target in TARGETS.items():
        doc = read_table(args.panels/(panel+'.json.gz'))
        config['panels'][panel] = sha(raw(doc))
        old = ledger['datasets']['transfer'] if panel == 'original' else hybrid
        require(doc['config']['transfer'] == sha(raw(old)) and
                doc['config']['fitting'] == sha(raw(ledger['datasets']['fixed'])), 'observations changed')
        tables = exhaust.optimize(doc['groups']['fit'])
        if panel == 'original':
            require(tables == ledger['tables']['policies'], 'fitting table changed')
        rows = doc['groups']['transfer']
        records = []
        for row, observed in zip(rows, old['records'], strict=True):
            spec = bank[row['i']]
            entry, names = replay(panel, spec, lib, nets, tables, row, observed)
            if records:
                require(names == static, 'static controls changed')
            static = names
            records.append(entry)
            if len(records) % 8 == 0:
                print(panel, len(records), round(cpu()-start, 2), flush=True)
                gc.collect()
        summary = summarize(rows, records, static, target)
        studies[panel] = dict(tables=tables, records=records, static=static, summary=summary)
        print(panel, 'three slots', summary['budgets']['3']['ceilings'], flush=True)
    output = dict(config=config, studies=studies)
    if args.check:
        require(raw(read_table(args.out)) == raw(output), 'assignment replay changed')
    else:
        write_table(args.out, output)
    print('assignment', sha(raw(output)), round(cpu()-start, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bank', 'ledger', 'hybrid', 'weights', 'matched', 'panels', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--check', action='store_true')
    run(p.parse_args())
