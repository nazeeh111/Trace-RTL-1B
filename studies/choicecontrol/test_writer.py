"""Exercise the frozen writer, input conventions and post-score attribution."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from bundle import DEFAULT, manifest
from contrasts import STRUCT, WIDTH
from domain import HERE, Graph, axes, evaluate, sha, shannon
from infer import ControlWriter, read_source, specification
from trajectory_audit import category, divergence, summarize


class FrozenWriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = HERE/'results'
        cls.seal = json.loads((cls.results/'lock.json').read_bytes())
        cls.writers = {name:ControlWriter(name) for name in DEFAULT}

    def test_released_files(self):
        paths, _ = manifest()
        self.assertEqual(paths, json.loads((self.results/'inference.json').read_bytes()))
        for arm, writer in self.writers.items():
            expected = {}
            if arm == 'learned':
                name = self.seal['recipes']['learned']['model']
                expected = {name:self.seal['models'][name]}
            self.assertEqual(writer.weights, expected)

    def test_masked_and_unmasked_channels(self):
        model = self.writers['learned'].controller
        self.assertEqual(model.meta['objective'], 'blind-gated')
        self.assertEqual(len(model.layers), 3)
        self.assertEqual(sum(x.size for pair in model.layers for x in pair), 2728)
        expected = np.tile(np.arange(WIDTH) < STRUCT, 2)
        np.testing.assert_array_equal(model.norm[1] != 0., expected)
        x = np.random.default_rng(5137).normal(size=(3, WIDTH)).astype(np.float32)
        y = x.copy()
        y[:, STRUCT:] += 1729.
        np.testing.assert_array_equal(model(x), model(y))
        other = ControlWriter('feedback').controller
        self.assertEqual(other.meta['objective'], 'gated')
        self.assertTrue(np.all(other.norm[1] > 0.))
        self.assertGreater(np.max(np.abs(other(x) - other(y))), 1.e-6)

    def test_changed_model_rejected(self):
        name = self.seal['recipes']['learned']['model']
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'lock.json').write_bytes((self.results/'lock.json').read_bytes())
            dest = root/'models'/name
            dest.mkdir(parents=True)
            replica = self.seal['recipes']['replicate']['model']
            (dest/'price.npz').write_bytes((self.results/'models'/replica/'price.npz').read_bytes())
            with self.assertRaisesRegex(ValueError, 'weight file changed'):
                ControlWriter('learned', root)

    def test_input_contract(self):
        for n, ys in ((1,[1]), (9,[3]), (3,[]), (3,[1]*17), (2,[16]), (2,[-1])):
            with self.assertRaises(ValueError):
                specification(n, ys)
        for data in (b'aig 3 2 1 1 0\n', b'aig 2 2 0 17 0\n'):
            with self.assertRaises(ValueError):
                read_source(data)

    def exercise(self, writer, n, out):
        table = tuple(out)
        pairs = writer.candidates(n, table)
        self.assertTrue(1 <= len(pairs) <= 3)
        ids = []
        for net, item in pairs:
            self.assertEqual(net.n, n)
            self.assertEqual(evaluate(net), table)
            meta = sha(net.binary())
            self.assertEqual(meta, item['aig'])
            self.assertEqual(evaluate(Graph.load(net.binary(), n, len(out))), table)
            ids.append(meta)
        self.assertEqual(len(ids), len(set(ids)))
        return ids

    def test_two_input_functions(self):
        writer = self.writers['learned']
        for y in range(16):
            if y in (0, 3, 5, 10, 12, 15):
                with self.assertRaisesRegex(ValueError, 'no nontrivial control'):
                    writer(2,[y])
            else:
                self.exercise(writer, 2, [y])

    def test_upper_shape_and_signed_duplicates(self):
        mask, pins = axes(8)
        a, b, c, d, e, f, g, h = pins
        t = ((a & ~e) & g) | (f & ~a & h)
        outputs = [0, mask, a, mask^b, c&d, t, t, mask^t, h&~e, a&b&g, c^e^f^h,
                   f&g, b|g, b^c^h, a|b|d, c|f]
        self.exercise(self.writers['learned'], 8, outputs)

    def test_graph_and_column_paths(self):
        example = read_source((HERE/'example.json').read_bytes())
        g = shannon(example.n, example.out)
        e = read_source(g.binary())
        self.assertEqual((e.n, e.out), (example.n, example.out))
        for writer in self.writers.values():
            before = self.exercise(writer, e.n, e.out)
            self.assertEqual(before, [sha(net.binary()) for net in writer(g)])
            self.assertEqual(before, self.exercise(writer, e.n, e.out))

    def test_scrambled_priorities_use_same_bundle(self):
        ordinary, _ = manifest()
        other, _ = manifest(('learned', 'hand', 'scramble'))
        self.assertEqual(ordinary['files'], other['files'])
        writer = ControlWriter('scramble')
        self.assertEqual(writer.weights, self.writers['learned'].weights)
        e = read_source((HERE/'example.json').read_bytes())
        answers = self.exercise(writer, e.n, e.out)
        self.assertEqual(answers, self.exercise(writer, e.n, e.out))


class Attribution(unittest.TestCase):
    def test_static_proof_requires_every_row(self):
        from demonstrate import failure
        from responses import AND, LINK, external
        from rewrite import Grammar
        mask, (x,y,z) = axes(3)
        a, b = y & ~x, z & ~x
        f = a & b
        g = Grammar(3, (f,))
        prefix = {f:(AND, a, b, 0)}
        plan = {**prefix, a:(AND, y, mask^x, 0), b:(AND, z, mask^x, 0)}
        choice = dict(target=a, choice=plan[a], alternative=(AND, mask^x, y, 0),
                      prices=[[1.,2.,0.],[1.,1.,0.]], care=mask)
        actual = external(g, prefix, a)
        self.assertNotEqual(actual, mask)
        with self.assertRaisesRegex(ValueError, 'care mask changed'):
            failure(g, plan, choice)
        note = failure(g, plan, choice, static=True)
        self.assertEqual(int(note['required'], 16), mask)
        self.assertEqual(int(note['force_low_errors'],16) | int(note['force_high_errors'],16), actual)
        hidden = dict(choice, alternative=(LINK, y, 0, 0))
        failure(g, plan, dict(hidden, care=actual))
        with self.assertRaisesRegex(ValueError, 'required row'):
            failure(g, plan, hidden, static=True)

    def test_exclusive_definitions(self):
        walks = [dict(retained={'aig':'c'}, factual={'aig':'a'}, probe={'aig':'c'}),
                 dict(retained={'aig':'b'}, factual={'aig':'b'}, probe={'aig':'d'})]
        for key, expected in zip('abcde', ['factual','retained','retained','probe','exclusive'],
                                 strict=True):
            self.assertEqual(category(key, walks), expected)

    def test_change_with_equal_graph(self):
        x = dict(factual={'aig':'a'}, menu=7, question=dict(step=2, action=4, applied=False,
                                                           aig='c'), retained={'aig':'a'})
        y = dict(x, question=dict(x['question'], action=5))
        q = divergence(x, y)
        self.assertEqual(q['different_nomination'], 1)
        self.assertEqual(q['different_site'], 0)
        self.assertEqual(q['different_probe'], 0)
        self.assertEqual(q['different_retained'], 0)

    def test_signed_population_contributions(self):
        totals = summarize([('exclusive', 1.5), ('factual', -2.), ('exclusive', -.5), ('tie', 0.)])
        self.assertEqual(totals['exclusive'], dict(wins=1, losses=1, ties=0, points=.25))
        self.assertEqual(sum(q['points'] for q in totals.values()), -.25)


if __name__ == '__main__':
    unittest.main()
