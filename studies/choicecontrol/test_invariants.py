"""Tests for exact cuts, conditional corrections and sequential proof."""
from itertools import product, permutations
import random
import unittest
from domain import axes, corpus, evaluate, checked
from responses import (AND, LINK, execute, external, influence, replay, render,
                       roots, links, repairs, advance, apply, result)
from rewrite import Grammar


def counterexample():
    """Two individually safe deletions can jointly falsify an output.

    A = !x & y, B = !x & z, F = A & B. Replacing either A by y or
    B by z is legal at first. After the second replacement the first
    requires a new proof, which now produces row 7.
    """
    m,(x,y,z) = axes(3)
    a,b = y&~x,z&~x
    f = a&b
    g = Grammar(3,[f])
    plan = {f:(AND,a,b,0)}
    initial = external(g,plan,a)
    other = external(g,plan,b)
    checked(not ((a^y)&initial) and not ((b^z)&other),'unexpected counterexample')
    plan[b] = LINK,z,0,0
    updated = external(g,plan,a)
    wrong = (a^y)&updated
    checked(wrong==1<<7,'expected concrete disagreement')
    broken = dict(plan)
    broken[a] = LINK,y,0,0
    checked(execute(g,broken)[0]^f==wrong,'wrong conflicting assignment')
    plan[a] = AND,m^x,y,0
    solution = replay(g,list(plan.items()),True)
    final = render(g,solution)
    return dict(before=initial,after=updated,failed=wrong,witnesses=[7],
                gates=final.score()[0]),g,broken


class Checks(unittest.TestCase):
    def test_reconvergence(self):
        data,g,broken = counterexample()
        self.assertEqual(data['gates'],2)
        with self.assertRaises(ValueError):
            replay(g,list(broken.items()))

    def test_exact_primitive(self):
        for k in range(5):
            for row in product(range(2),repeat=3):
                a = k,*row
                for j,d in enumerate(influence(1,a)):
                    alt = list(a)
                    alt[j+1] ^= 1
                    self.assertEqual(result(a)^result(alt),d)

    def test_every_three_input_target(self):
        for f in range(128):
            g = Grammar(3,[f])
            if f in g.leaves:
                continue
            choices = g.options(f)
            self.assertTrue(choices)
            for a,deps in choices.items():
                self.assertEqual(g.norm(result(a)),f)
                self.assertTrue(all(g.rank(d)<g.rank(f) for d in deps))

    def test_care(self):
        r = random.Random(10583)
        for n in (3,5,6):
            g = Grammar(n,[])
            for _ in range(440):
                t = g.norm(r.getrandbits(1<<n))
                if t in g.leaves:
                    continue
                p = {t:()}
                c = r.getrandbits(1<<n)&r.getrandbits(1<<n)
                for v in g.project(c&t,c&~t,tuple(range(n))):
                    self.assertEqual((v^t)&c,0)
                for a,children in repairs(g,t,p,c).items():
                    v = result(a) ^ (g.m if apply(g,t,a) else 0)
                    self.assertEqual((v^t)&c,0)
                    self.assertTrue(all(g.rank(h)<g.rank(t) for h in children))

    def test_origins(self):
        rows,_ = corpus()
        self.assertEqual(len(rows),len({q.key for q in rows}))
        self.assertEqual(len(rows),len({q.identity for q in rows}))
        by_name = {}
        for e in rows:
            self.assertEqual(e.split,by_name.setdefault(e.family,e.split))

    def test_bit_sliced_care(self):
        from hand import Costs,draw
        from responses import batch_care,current_care
        rng = random.Random(24988)
        for n in (3,4,5):
            for j in range(5):
                out = [rng.getrandbits(1<<n) for _ in range(5)]
                g = Grammar(n,out)
                plan = draw(Costs(g))
                masks = batch_care(g,plan)
                prefix = {}
                for t,a in plan.items():
                    self.assertEqual(masks[t],external(g,prefix,t))
                    self.assertEqual(masks[t],current_care(g,prefix,t))
                    prefix[t] = a

    def test_memoized_observations(self):
        from hand import Costs,draw
        from responses import Observer,current_care
        from runtime import FastObserver
        rng = random.Random(71939)
        for j in range(3):
            g = Grammar(4,[rng.getrandbits(16) for _ in range(4)])
            costs = Costs(g)
            plan = draw(costs)
            slow,fast = Observer(costs),FastObserver(costs)
            pending = roots(g)
            prefix = {}
            for t,a in plan.items():
                care = current_care(g,prefix,t)
                slow.prepare(pending,t)
                fast.prepare(pending,t)
                for opt in g.options(t)|repairs(g,t,pending,care):
                    args = pending,t,opt,care
                    self.assertEqual(tuple(slow.observation(*args)),fast.observation(*args))
                prefix[t] = a
                pending = advance(g,pending,t,a)

    def test_changed_prefixes(self):
        from design import Method,walk
        from hand import Costs
        from runtime import FastObserver
        from responses import current_care,invoke
        rng = random.Random(4271)
        replacements = 0
        for i in range(12):
            g = Grammar(4,tuple(rng.getrandbits(16) for _ in range(5)))
            graph,r = walk(FastObserver(Costs(g)),None,Method(),i)
            plan = {}
            for t,a in r['trace']:
                sensitive = external(g,plan,t)
                self.assertEqual(current_care(g,plan,t),sensitive)
                value = invoke(a,*a[1:]) ^ (g.m if apply(g,t,a) else 0)
                self.assertEqual((value^t)&sensitive,0)
                replacements += value!=t
                plan[t] = a
                self.assertEqual(execute(g,plan),g.out)
            self.assertEqual(evaluate(graph),g.out)
        self.assertGreater(replacements,0)

    def test_internal_truth(self):
        from domain import Graph
        from hidden import hidden
        m,(_,y,z) = axes(3)
        graph = Graph(3)
        intern = graph.AND(4,6)
        graph.out = [graph.AND(2,intern^1)]
        self.assertEqual(hidden(graph),{min(y&z,m^(y&z))})
        graph.out.append(intern)
        self.assertFalse(hidden(graph))

    def test_reduced_signature(self):
        from types import SimpleNamespace
        from sensitivity import signatures
        _,a = axes(4)
        m,b = axes(6)
        first = SimpleNamespace(n=4,out=(a[1]&a[2],))
        second = SimpleNamespace(n=6,out=(m^(b[4]&~b[0]),))
        self.assertEqual(list(signatures(first)),list(signatures(second)))

    def test_failed_arm_scores_zero(self):
        from trial import decide
        from score import observation
        answers,arm = decide(None,{},None,180.)
        self.assertEqual(answers,[])
        row = dict(arms={'lost':arm},source={'aig':'s'},
                   table={'s':dict(area=22.,slack=.1,cec=True)})
        q = observation(row,'lost',3)
        self.assertEqual(q['gain'],0.)
        self.assertEqual(q['errors'],1)
        self.assertEqual(q['best'],22.)

    def test_rejected_slot_still_counts(self):
        from score import observation
        ok = dict(cec=True,slack=.8)
        arm = dict(charged=1.,submitted=3,proposals=[
            dict(proof=8,aig='late'),dict(error='proof',aig='invalid'),
            dict(proof=8,aig='last')])
        row = dict(arms={'test':arm},source={'aig':'source'},card={'n':3},
                   table={'source':dict(ok,area=20.),'late':dict(ok,area=4.,slack=-.1),
                          'last':dict(ok,area=15.)})
        first = observation(row,'test',1)
        three = observation(row,'test',3)
        self.assertEqual((first['attempts'],first['gain'],first['late']),(1,0.,1))
        self.assertEqual((three['attempts'],three['gain'],three['late'],three['errors']),
                         (3,25.,1,1))
        row['table']['source'] = dict(error='tool')
        self.assertEqual(observation(row,'test',3)['gain'],0.)

    def test_single_question_preserves_walk(self):
        from unittest.mock import patch
        from single import run
        from design import Method,walk
        from hand import Costs
        from runtime import FastObserver
        rng = random.Random(88349)
        # Zero pair adjustments reduce the neural priority to the hand gap.
        def zero(rows):
            return [0.]*len(rows)
        def policy(strategy):
            return dict(kind='single',budget=dict(queries=1,strategy=strategy))
        n = 4
        out = tuple(rng.getrandbits(1<<n) for _ in range(4))
        with patch('single.conventional',lambda g:float(g.score()[0])):
            fixed,q = run(n,out,policy('nearest'),None)
            neutral,h = run(n,out,policy('learned'),zero)
        self.assertEqual([g.binary() for g,_ in fixed],[g.binary() for g,_ in neutral])
        self.assertEqual(q['counts']['speculations'],h['counts']['speculations'])
        self.assertGreater(h['counts']['speculations'],0)
        self.assertLessEqual(h['counts']['speculations'],8)
        self.assertLessEqual(len(neutral),3)
        grammar = Grammar(n,out)
        obs = FastObserver(Costs(grammar))
        for graph,x in neutral:
            self.assertEqual(evaluate(graph),out)
            self.assertEqual(len(x['questions']),1)
            probe = x['questions'][0]
            pos = probe['step']
            _,ref = walk(obs,None,Method(),x['id'])
            _,alt = walk(obs,None,Method(),x['id'],force=probe)
            self.assertEqual(ref['trace'][:pos],alt['trace'][:pos])
            self.assertNotEqual(ref['trace'][pos],alt['trace'][pos])
            self.assertEqual(probe['applied'],alt['score'][0]<ref['score'][0])
            self.assertEqual(x['aig'],(alt if probe['applied'] else ref)['aig'])
            with self.assertRaises(ValueError):
                walk(obs,None,Method(),x['id'],force=dict(probe,care=probe['care']^1))

    def test_joint_removal_prediction(self):
        from contrasts import projected
        m,(x,y,z) = axes(3)
        a,b = y&~x,z&~x
        target = a&b
        g = Grammar(3,[target])
        vector,saved = projected(g,target,(AND,a,b,0),m,(a,b),(1.,1.),g.leaves)
        self.assertEqual(saved,1.)
        self.assertEqual(vector[-2:],[.5,.5])

    def test_intervention_reference(self):
        from counter_teacher import complete
        from design import Method,walk,STYLES
        from hand import Costs
        from runtime import FastObserver
        rng = random.Random(491133)
        g = Grammar(5,tuple(rng.getrandbits(32) for _ in range(4)))
        class Neutral:
            paired = True
            def __call__(self,rows):
                return [0.]*len(rows)
        for i in (0,1,4):
            plan,bank = complete(FastObserver(Costs(g)),STYLES[i],collect=True)
            self.assertTrue(bank)
            for model in (None,Neutral()):
                graph,r = walk(FastObserver(Costs(g)),model,Method(),i)
                self.assertEqual(r['trace'],list(plan.items()))
                self.assertEqual(graph.binary(),render(g,plan).binary())

    def test_provisional_response(self):
        from provisional import probe
        from domain import shannon
        rng = random.Random(103061)
        for _ in range(3):
            n = 4
            mask,pins = axes(n)
            out = tuple(rng.getrandbits(1<<n) for _ in range(3))
            g = shannon(n,out)
            targets,care = probe(g)
            for j,sensitivity in enumerate(care):
                bits = [0,*pins]
                def read(w):
                    return bits[w//2] ^ (mask if w&1 else 0)
                for i,(a,b) in enumerate(g.gates[n+1:]):
                    v = read(a)&read(b)
                    if i==j:
                        self.assertEqual(v,targets[i+n+1])
                    bits.append(v ^ (mask if i==j else 0))
                observed = 0
                for y,w in zip(out,g.out,strict=True):
                    observed |= y^read(w)
                self.assertEqual(observed,sensitivity)

    def test_experiment_rebuild(self):
        from counter_teacher import complete
        from design import STYLES
        from experiments import apply_edits
        from hand import Costs
        from runtime import FastObserver
        rng = random.Random(60511)
        for _ in range(4):
            g = Grammar(5,tuple(rng.getrandbits(32) for _ in range(5)))
            obs = FastObserver(Costs(g))
            style = STYLES[0]
            direct,points = complete(obs,style,collect=True)
            repeated,counts,_ = apply_edits(obs,style,{},1.)
            self.assertEqual(direct,repeated)
            proposals = {t:dict(target=t,step=step,care=care,reference=acts[0],
                                action=acts[1],value=1.)
                         for step,pending,t,care,acts,prices in points}
            joint,events,first = apply_edits(obs,style,proposals,2.)
            self.assertGreater(events['changed'],0)
            self.assertIsNotNone(first)
            self.assertEqual(evaluate(render(g,joint)),g.out)
            replay(g,list(joint.items()),check_every=True)

    def test_orders(self):
        from baselines import ordered
        from rewrite import PRICE
        n = 4
        g = Grammar(n,(10545,1721,731))
        def plain(order):
            goals = set(g.goals)
            cost = 0
            for j in order:
                new = set()
                for w in goals:
                    a,b = g.cof(w,j)
                    u,v = map(g.norm,(a,b))
                    if a!=b:
                        k = 0 if not u*v else 1 if u==v else 2
                        cost += round(100*PRICE[k])
                    new.update((u,v))
                goals = new-g.leaves.keys()
            return cost,order
        expected = sorted(map(plain,permutations(range(n))))
        self.assertEqual(ordered(g,9),expected[:9])


if __name__=='__main__':
    print(counterexample()[0])
    unittest.main()
