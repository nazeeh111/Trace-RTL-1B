"""Adversarial denominator and attribution tests, no processor files."""
import unittest
from transfer_results import aggregate,estimate,score,contrast,locked


def result(i,gain,physical=None):
    v=dict(first=dict(gains=dict(best8=gain/2)),best=dict(gains=dict(best8=gain)))
    if physical is not None:v['routed_gain']=physical
    else:v['pending_layout']=True
    return dict(id=str(i),family=str(i),repository=str(i),enrolled=True,qualified=True,observed=dict(net=v))


class Metrics(unittest.TestCase):
    def test_frozen(self):
        protocol,recipe=locked()
        self.assertEqual(len(recipe['plans']),160)
        self.assertEqual(protocol['outcomes']['primary'],'assembled_posterior_routed')

    def test_coverage(self):
        rows=[result(1,.25,.14),dict(id='2',family='2',repository='2',enrolled=False),
                   dict(id='3',family='3',repository='3',enrolled=True,qualified=False)]
        z=contrast(rows,'net')
        self.assertEqual(z['ties'],2)
        self.assertAlmostEqual(z['difference']['mean'],25/3)
        self.assertAlmostEqual(contrast(rows,'net',stage='physical')['difference']['mean'],14/3)
        self.assertEqual(contrast(rows,'net','other')['pending'],['1'])
        self.assertAlmostEqual(contrast(rows,'net',stage='first')['difference']['mean'],12.5/3)

    def test_pending(self):
        rows=[result(1,.25),dict(id='2',enrolled=True,pending=True)]
        self.assertEqual(contrast(rows,'net',stage='physical')['pending'],['1','2'])
        self.assertNotIn('difference',contrast(rows,'net'))

    def test_unit(self):
        q=[dict(family='a',repository='x'),dict(family='a',repository='x'),
           dict(family='a',repository='y'),dict(family='b',repository='z')]
        v=aggregate(zip(q,[1.,3.,6.,12.]))
        self.assertEqual(v,dict(a=4.,b=12.))
        u=estimate(v)
        self.assertEqual(u['mean'],8.)
        self.assertEqual(u['leave_one_out'],dict(a=12.,b=4.))
        self.assertEqual(u['interval'],[4.,12.])
        self.assertEqual(u,estimate(v))

    def test_no_credit(self):
        self.assertRaises(ValueError,score,result(1,1.),'net','best')
        self.assertRaises(ValueError,score,result(1,.05,-.1),'net','physical')


if __name__=='__main__':unittest.main()

