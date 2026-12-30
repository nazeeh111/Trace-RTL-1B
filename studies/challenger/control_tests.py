"""Small deterministic tests of the synthetic counterfactual diagnostics."""
from itertools import combinations, product
from math import comb
from types import SimpleNamespace

from assignment import Feedback, matching, partitions, rearrange, ceilings, select, DRAWS
from ballot import LearnedForecast
from cohort import require, torch, np
from deadline_transfer import summarize, LIMITS
from matched_controls import relabel
from potential_cost import Panel
from response_basis import bases, decode, expand
from surrogate import scramble


def mask_certificate():
    """Exhaust the legal unsigned bases and the version with a free second sign."""
    def flip_y(mask):
        return ((mask & 3) << 2) | (mask >> 2)

    logic = SimpleNamespace(AND=lambda a, b:a & b)
    for t, x, w in product(range(16), range(2), range(2)):
        actual = decode(logic, t, x, w, (1-x) & (1-w), x & w, x ^ w)
        require(actual == (t >> (x+2*w)) & 1, 'wrong primitive truth table')
    all_bases = bases()
    expected = {b for k in (1, 2, 3) for b in combinations(range(1, 15), k)}
    require(len(all_bases) == len(expected) == 469 and {b for _, b, _ in all_bases} == expected,
            'incomplete mask catalogue')
    universal = [set(), set()]
    best = [[0, 0] for _ in range(3)]
    for _, masks, table in all_bases:
        outputs = {}
        for enabled in range(1 << len(masks)):
            v = 0
            for i in range(4):
                if any((enabled >> j) & (m >> i) & 1 for j, m in enumerate(masks)):
                    v |= 1 << i
            for pulse in (0, 1):
                outputs[enabled, pulse] = v ^ (15*pulse)
        support = set(outputs.values())
        for t in range(16):
            keys = {k for k, v in outputs.items() if v == t}
            require(set(table[t]) == keys, 'incorrect union encodings')
            for toggle in (0, 1):
                rows = ((0, t), (1, flip_y(t)))
                actual = expand((toggle, rows), table)
                expected_words = {(f | (s << 1) | (p << 4) | ((p ^ toggle) << 5))
                                  for f, y in rows for (s, p), v in outputs.items() if v == y}
                require(set(actual) == expected_words, 'incorrect signed decoder')
        for j, reachable in enumerate((support, support | {flip_y(t) for t in support})):
            k = len(masks)-1
            best[k][j] = max(best[k][j], len(reachable))
            if len(reachable) == 16:
                universal[j].add(masks)
    rows = (1, 2, 4, 8)
    singletons = set(combinations(rows, 3))
    stars = {tuple(sorted(center | row for row in rows if row != center)) for center in rows}
    require(universal == [singletons, singletons | stars] and
            best == [[4, 6], [8, 12], [16, 16]], 'universal mask classification')


def exchange():
    rows = [dict(width=16), dict(width=16), dict(width=32)]
    blocks = partitions(rows, ('width',))
    swaps = rearrange(len(rows), blocks)
    require(np.all(np.sort(swaps[:, :2], axis=1) == [0, 1]) and
            np.all(swaps[:, 2] == 2), 'assignment crossed a block')
    scores = np.eye(3)
    cards = np.array([[0], [1], [0]])
    result = matching(scores, cards, blocks, swaps)
    np.testing.assert_allclose([result['mean'], result['permuted'], result['advantage']],
                               [2/3, 1/3, 1/3])
    constant = matching(scores, np.zeros((3, 1), dtype=int), blocks, swaps)
    require(constant['tail'] == DRAWS and constant['advantage'] == 0., 'fixed rule intervention')
    scores = np.zeros((3, 60))
    scores[np.arange(3), np.arange(3)] = 12.
    stats = ceilings(scores, 3)
    require(stats['best_fixed'] == 12. and stats['best_fixed_slots'] == [0, 1, 2],
            'incorrect exact triple')
    np.testing.assert_allclose(stats['uniform'], 12.*comb(59, 2)/comb(60, 3))


def channels():
    # These covariances transmit an area error to delay and vice versa.
    mu = np.log([[100., 2.], [110., 1.9], [120., 1.8], [130., 1.7]])
    cov = np.eye(8)*.01
    cov[0, 3] = cov[3, 0] = .005
    cov[1, 4] = cov[4, 1] = .006
    p = LearnedForecast(mu, np.full_like(mu, .1), cov).check()
    observation = [(0, np.exp(mu[0] + .1))]
    expected = {
        'cap':(0., 0.), 'zero':(0., 0.),
        'drop_area':(0., .06), 'drop_delay':(.05, 0.)
    }
    for mode, shifts in expected.items():
        changed = Feedback(p, mode).conditional(None, observation)
        error = changed.mean - p.mean
        np.testing.assert_allclose([error[1, 1], error[2, 0]], shifts, atol=1.e-12)
        require((changed.std[1, 1] == .1) == (mode == 'cap'), 'uncertainty ablation')
    voter = SimpleNamespace(keys=list(range(4)), kernel=np.eye(4), all=list(range(4)))
    queries = []
    def observe(i):
        queries.append(i)
        return dict(area=100.+i, slack=.1*i)
    choices = select(voter, Feedback(p, 'cap'), observe)
    require(queries == choices and len(set(choices)) == 3, 'read an unchosen outcome')


def alignment():
    rows = []
    for j in range(6):
        y = np.arange(24, dtype=float).reshape(12, 2) + 100*j
        rows.append(Panel(j, str(j), [], np.empty((0, 0)), y, {}))
    seed = 5171
    before = torch.get_rng_state().clone()
    joint, _ = relabel('joint', seed, rows)
    independent, _ = relabel('policy', seed, rows)
    require(torch.equal(before, torch.get_rng_state()), 'label order changed global RNG')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+1)
        for row, alt in zip(rows, joint, strict=True):
            np.testing.assert_array_equal(row.y[torch.randperm(12).tolist()], alt.y)
    y = torch.tensor(np.concatenate([r.y for r in rows]))
    ids = [np.arange(12)+12*j for j in range(len(rows))]
    expected = scramble(y, ids, seed).numpy()
    np.testing.assert_array_equal(expected, np.concatenate([r.y for r in independent]))


def deadlines():
    # Below 1 ns nothing is feasible. The 2 ns cheapest circuit needs 1.8 ns.
    row = dict(history=['fast', 'small'], metrics=dict(
        fast=dict(area=120., slack=1.), small=dict(area=100., slack=.2)))
    names = ('joint', 'joint_adapt', 'policy', 'policy_adapt')
    actions = []
    for t in LIMITS:
        ids = [int(t >= 1.8), 0, 1]
        choices = {key:ids for name in names for key in (name, 'aligned_'+name)}
        actions.append(dict(choices=choices, fixed={'1':{}}))
    result = summarize([row], [dict(offers=actions)], 1, 'policy')
    m = result['methods']['policy']
    require(m['timely'] == result['possible'] == len(LIMITS)-1 and
            m['avoidable_misses'] == 0 and m['area_loss'] == 0., 'deadline accounting')
    require(m['repricing']['points'] > 0. and m['credit'] > m['locked'], 'target shift')


if __name__ == '__main__':
    torch.set_num_threads(1)
    mask_certificate()
    exchange()
    channels()
    alignment()
    deadlines()
    print('verified 469 bases, slot permutation, feedback channels, seed alignment and timing credit')
