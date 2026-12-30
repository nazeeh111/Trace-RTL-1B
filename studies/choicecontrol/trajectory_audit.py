"""Trace paired outcomes back to all eight original walks.

This post-score replay recovers even the discarded probes of the two
policies. It creates no new interventions or physical measurements.
A winning graph is classified by where it occurred in the losing search.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
from advantages import policy
from contrasts import neighboring, parent
from design import Method, walk
from domain import checked, corpus, raw, sha
from experiments import Budget, plan_queries
from hand import Costs, Grammar
from runtime import FastObserver
from sensitivity import gain
from writer_tools import conventional


def inspect_walk(obs, style_id, arms):
    """Reconstruct the shared prefixes, then each distinct nominated fork once."""
    points = []
    style = None
    g = obs.g

    def record(current, step, pending, t, care, actions, fees, chosen):
        nonlocal style
        style = current
        ids = neighboring(g, pending, t, actions, fees)
        if ids and ids[0] == chosen:
            points.append((step, pending, t, care, [actions[i] for i in ids],
                           [fees[i] for i in ids]))

    def describe(graph, item):
        return dict(aig=item['aig'], nodes=graph.score()[0], trace=sha(raw(item['trace'])),
                    virtual=conventional(graph))

    method = Method()
    base, before = walk(obs, None, method, style_id, observe=record)
    original = describe(base, before)
    results = {}
    probes = {}
    for name, (budget, learner) in arms.items():
        salt = int(sha(raw([budget.seed, g.n, g.out, style_id]))[:16], 16)
        nominations, count = plan_queries(obs, points, style, budget, learner, salt)
        row = dict(style=style_id, menu=count, factual=original, probe=None,
                   question=None, admitted=False, retained=original)
        if nominations:
            (priority, step, rival, point), = nominations
            _, _, target, care, actions, _ = point
            force = dict(step=step, target=target, care=care, reference=actions[0],
                         action=actions[rival])
            key = step, rival
            if key not in probes:
                branch, after = walk(obs, None, method, style_id, force=force)
                checked(before['trace'][:step] == after['trace'][:step], 'changed prefix')
                checked(after['trace'][step] == (target, actions[rival]), 'lost intervention')
                probes[key] = describe(branch, after)
            other = probes[key]
            applied = other['nodes'] < original['nodes']
            question = dict(force, priority=priority, aig=other['aig'],
                            value=other['nodes'], applied=applied)
            changed = parent(g, target, actions[rival]) ^ parent(g, target, actions[0])
            checked(not (changed & care), 'illegal local row change')
            row.update(probe=other, question=question, admitted=applied,
                       changed_rows=changed.bit_count(), retained=other if applied else original)
        results[name] = row
    return results


def match(record, walks):
    """Require the unmeasured replay to reproduce the actual submissions."""
    unique = {}
    for walk in walks:
        unique.setdefault(walk['retained']['aig'], walk)
    search = record['search']
    checked(len(unique) == search['distinct'], 'distinct survivors')
    checked(sum(x['menu'] for x in walks) == search['counts']['candidates'], 'menus')
    checked(sum(bool(x['question']) for x in walks) == search['counts']['speculations'],
            'speculative budget')
    ranked = sorted(unique.values(), key=lambda x: x['retained']['virtual'])
    for x, actual in zip(ranked[:3], record['proposals'], strict=True):
        graph = x['retained']
        checked(actual['aig'] == graph['aig'] and actual['id'] == x['style']
                and actual['score'][0] == graph['nodes']
                and actual['virtual'] == graph['virtual']
                and sha(raw(actual['trace'])) == graph['trace'], 'survivor changed')
        qs = actual.get('questions', [])
        checked(len(qs) == int(bool(x['question'])), 'probe count')
        if qs:
            q = {k:v for k,v in qs[0].items() if k != 'activation'}
            checked(raw(q) == raw(x['question']) and actual['reference'] == x['factual']['aig']
                    and actual['base_value'] == x['factual']['nodes'], 'different probe')


def divergence(left, right):
    result = Counter(walks=1)
    a, b = left['question'], right['question']
    checked(left['factual'] == right['factual'] and left['menu'] == right['menu']
            and bool(a) == bool(b), 'different opportunities')
    if a:
        site = a['step'] != b['step']
        action = site or a['action'] != b['action']
        result.update(nominated=1, different_site=site, different_nomination=action,
                      different_probe=a['aig'] != b['aig'],
                      learned_only=a['applied'] and not b['applied'],
                      hand_only=b['applied'] and not a['applied'],
                      both=a['applied'] and b['applied'],
                      neither=not (a['applied'] or b['applied']),
                      different_retained=left['retained']['aig'] != right['retained']['aig'])
    return result


def winner(row, name, slots):
    arm = row['arms'][name]
    savings = gain(row, arm, slots)
    if savings == 0.:
        return savings, None
    choices = []
    for j, item in enumerate(arm['proposals'][:slots]):
        if 'error' in item:
            continue
        metric = row['table'][item['aig']]
        if metric.get('cec') and 0. <= metric.get('slack', -1.) <= 2. and metric.get('area', 0.) > 0.:
            choices.append((metric['area'], j, item['aig']))
    return savings, min(choices)[2]


def category(key, opponent):
    """Use the same mutually exclusive classification in both directions."""
    for bucket in ('retained', 'factual', 'probe'):
        if any(w[bucket] and w[bucket]['aig'] == key for w in opponent):
            return bucket
    return 'exclusive'


def summarize(cases):
    groups = defaultdict(list)
    for bucket, delta in cases:
        groups[bucket].append(delta)
    return {key:dict(wins=sum(v > 0 for v in vals), losses=sum(v < 0 for v in vals),
                     ties=sum(v == 0 for v in vals), points=sum(vals)/len(cases))
            for key, vals in sorted(groups.items())}


def audit(folder, details=None):
    sealed = json.loads((folder/'lock.json').read_bytes())
    summary = json.loads((folder/'summary.json').read_bytes())
    data = gzip.decompress((folder/'receipts.json.gz').read_bytes())
    checked(summary['receipts'] == sha(data) and summary['protocol'] == sha(raw(sealed)),
            'receipt changed')
    archive = json.loads(data)
    checked(archive['cfg'] == sealed, 'protocol mismatch')
    labels = ['blind_gate'] if sealed['fold'] == 'dev' else ['learned', 'replicate']
    arms = {}
    for name in ['hand', *labels]:
        recipe = sealed['recipes'][name]
        checked(recipe['kind'] == 'single' and Method(**recipe.get('method', {})) == Method(),
                'different initial walks')
        spec = Budget(**recipe['budget'])
        checked(spec.queries == 1 and spec.value == 'nodes', 'different admission')
        model = None
        if 'model' in recipe:
            tag = recipe['model']
            model = policy(folder/'models'/tag/'price.npz')
            checked(sealed['models'][tag] == model.key, 'model changed')
        arms[name] = spec, model
    examples, _ = corpus(sealed['fold'])
    rows = sorted((e for e in examples if e.split == sealed['fold']),
                  key=lambda e:(e.index, e.family))
    totals = {name:Counter() for name in labels}
    cases = {(name, slots):[] for name in labels for slots in (1,3)}
    digests = {}
    for i, (e, r) in enumerate(zip(rows, archive['rows'], strict=True)):
        checked(e.card() == r['card'], 'wrong parent')
        obs = FastObserver(Costs(Grammar(e.n, e.out)))
        walks = [inspect_walk(obs, j, arms) for j in range(Method().rounds)]
        by_arm = {name:[w[name] for w in walks] for name in arms}
        digests[e.name] = sha(raw(by_arm))
        if details:
            details.write(raw(dict(parent=e.name, walks=by_arm)) + b'\n')
        for name in arms:
            if 'error' not in r['arms'][name]:
                match(r['arms'][name], by_arm[name])
        for name in labels:
            for w in walks:
                totals[name].update(divergence(w[name], w['hand']))
            for slots in (1, 3):
                a, left = winner(r, name, slots)
                b, right = winner(r, 'hand', slots)
                bucket = 'tie'
                if any('error' in r['arms'][arm] for arm in (name, 'hand')):
                    bucket = 'failed'
                elif a != b:
                    bucket = (category(left, by_arm['hand']) if a > b else
                              category(right, by_arm[name]))
                cases[name, slots].append((bucket, a-b))
        if i % 12 == 11:
            print('matched', i+1, flush=True)
    panel = {}
    for (name, slots), values in cases.items():
        base = summary['panel'][str(slots)]['scores']
        diff = base[name]['gain'] - base['hand']['gain']
        tally = summarize(values)
        checked(abs(sum(q['points'] for q in tally.values()) - diff) < 1.e-9, 'gain accounting')
        panel.setdefault(name, {})[str(slots)] = tally
    return dict(protocol=summary['protocol'], receipts=summary['receipts'], parents=len(rows),
                walks=totals, trajectory_digest=sha(raw(digests)), outcomes=panel)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--details', type=Path, help='save the full recovered walks as fresh JSON lines')
    args = p.parse_args()
    if args.details:
        with args.details.open('xb') as stream:
            result = audit(args.folder, stream)
    else:
        result = audit(args.folder)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(payload)
    print(payload, end='')
