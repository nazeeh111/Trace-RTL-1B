"""Reference orbits and synthetic-only tests of the overlap guard."""
from itertools import permutations, product
import json
from pathlib import Path
import random
import tempfile
import unittest
from domain import Graph, axes, corpus, shannon
from overlap import build_index, canonical, check, fingerprint, load_index, manifest


def translate(n, columns, order, phases):
    """Independent assignment-by-assignment input relabeling."""
    words = [sum(((i >> b) & 1) << j for b,j in enumerate(order)) ^ phases
             for i in range(1 << n)]
    return tuple(sum(((y >> source) & 1) << i for i,source in enumerate(words))
                 for y in columns)


def minimum(n, outputs):
    """Enumerate signed input and signed output permutations directly."""
    mask = (1 << (1 << n)) - 1
    return min(tuple(y ^ flip for y, flip in zip(signed, phase, strict=True))
               for order in permutations(range(n))
               for signs in range(1 << n)
               for signed in permutations(translate(n, outputs, order, signs))
               for phase in product((0, mask), repeat=len(outputs)))


class Canonicalization(unittest.TestCase):
    def verify_partition(self, n, outputs):
        forward, reverse = {}, {}
        for words in product(range(1 << (1 << n)), repeat=outputs):
            reference = minimum(n, words)
            candidate = canonical(n, words)
            self.assertEqual(forward.setdefault(reference, candidate), candidate)
            self.assertEqual(reverse.setdefault(candidate, reference), reference)
        return len(forward)

    def test_all_three_input_functions(self):
        self.assertEqual(self.verify_partition(3, 1), 14)

    def test_all_two_input_output_pairs(self):
        self.verify_partition(2, 2)

    def test_simultaneous_permutation_required(self):
        _, (a,b,c,d) = axes(4)
        star = (a&b, a&c, a&d)
        path = (a&b, b&c, c&d)
        x,y = (fingerprint(shannon(4, cols)) for cols in (star, path))
        self.assertEqual(x['columns'], y['columns'])
        self.assertNotEqual(x['npn'], y['npn'])
        self.assertNotEqual(x['reduced'], y['reduced'])

    def test_ties_and_permutations(self):
        rng = random.Random(89403)
        for n in range(2, 9):
            mask, pins = axes(n)
            parity = sum((i.bit_count() % 2) << i for i in range(1 << n))
            majority = sum((i.bit_count() * 2 >= n) << i for i in range(1 << n))
            for cols in ((parity,), (majority,), (parity, majority, pins[0], 0, parity),
                         tuple(rng.getrandbits(1 << n) for _ in range(16))):
                representative = canonical(n, cols)
                for _ in range(4):
                    order = rng.sample(range(n), n)
                    perm = list(translate(n, cols, order, rng.randrange(1 << n)))
                    rng.shuffle(perm)
                    changed = tuple(y ^ rng.choice((0, mask)) for y in perm)
                    self.assertEqual(representative, canonical(n, changed))

    def test_shape_checked_first(self):
        with self.assertRaisesRegex(ValueError, 'unsupported control shape'):
            fingerprint(Graph(65))


class Enrolled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()
        cls.summary = manifest(cls.index)
        examples, _ = corpus('test')
        first = {}
        for e in examples:
            first.setdefault(e.family, e)
        cls.first = list(first.values())

    def test_counts_and_private_cache(self):
        self.assertEqual(self.summary['all']['npn']['classes'], 1212)
        self.assertEqual(len(self.summary['families']), 21)
        self.assertEqual([self.summary['splits'][s]['parents'] for s in ('fit','dev','test')],
                         [960, 60, 192])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'lookup.json'
            path.write_text(json.dumps(self.index))
            self.assertEqual(load_index(path, self.summary), self.index)
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed closure index'):
                load_index(path, self.summary)

    def test_every_family(self):
        rng = random.Random(49474)
        for e in self.first:
            result = check(shannon(e.n, e.out), self.index)
            self.assertEqual(result['splits'][e.split]['ordered'], 1)
            self.assertEqual(result['splits'][e.split]['columns'], len(e.out))
            self.assertNotIn(e.identity, json.dumps([self.summary, result]))
            mask, _ = axes(e.n)
            perm = translate(e.n, e.out, rng.sample(range(e.n), e.n), rng.randrange(1 << e.n))
            changed = tuple(mask ^ y for y in perm[::-1])
            result = check(shannon(e.n, changed), self.index)
            self.assertEqual(result['splits'][e.split]['npn'], 1)
            padded = [(y << (1 << e.n)) | y for y in changed]
            full, pins = axes(e.n+1)
            padded.extend((0, full, pins[-1], full ^ padded[0]))
            result = check(shannon(e.n+1, padded), self.index)
            self.assertTrue(result['whole'])
            self.assertEqual(result['counts']['npn'], 0)
            self.assertEqual(result['splits'][e.split]['reduced'], 1)
            self.assertEqual(result['nontrivial_columns'], len(e.out)+1)

    def test_constituent_and_trivial(self):
        e = self.first[0]
        result = check(shannon(e.n, e.out[:1]), self.index)
        self.assertTrue(result['any_column'])
        self.assertFalse(result['whole'])
        mask, pins = axes(4)
        result = check(shannon(4, (0, mask, pins[0], mask^pins[1])), self.index)
        self.assertFalse(result['any_column'])
        self.assertFalse(result['whole'])


if __name__ == '__main__':
    unittest.main()
