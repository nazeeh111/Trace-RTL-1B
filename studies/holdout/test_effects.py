"""Check sign tests, deployment denominators and proof boundaries."""
import unittest
from effects import (CLASSICAL,paired,clusters,signflip,saving,review,Path,read_gz,SEED,np,math)


class Comparisons(unittest.TestCase):
    def test_absence(self):
        record=dict(pending=True,observed={})
        self.assertIsNone(saving(record,'respond','routed'))
        del record['pending']
        self.assertEqual(saving(record,'respond','routed'),0.)
        record.update(eligible=True,qualified=True)
        self.assertIsNone(saving(record,'respond','best_best8'))
        record['observed']={k:dict(best=dict(gains=dict(abc=.05,best8=.025)),
                         first=dict(gains=dict(abc=.04,best8=.01)),pending_layout=True)
                         for k in (*CLASSICAL,'respond')}
        self.assertIsNone(saving(record,'respond','routed'))
        self.assertIsNone(saving(record,'oracle','routed'))
        self.assertEqual(saving(record,'oracle','best_best8'),2.5)
        self.assertEqual(saving(record,'oracle','first_best8'),1.)
        record.update(qualified=False)
        self.assertEqual(saving(record,'respond','routed'),0.)
        self.assertEqual(saving(record,'respond','best_abc'),5.)
        self.assertEqual(saving(record,'respond','best_best8'),0.)

    def test_incomplete(self):
        rows=[dict(id=str(x),family=str(x//2)) for x in range(6)]
        t=paired(rows,[0,3,0,None,9,1],[0,2,3,4,None,1],True)
        self.assertIsNone(t['mean'])
        self.assertNotIn('interval',t)
        self.assertEqual((t['win'],t['loss'],t['tie'],t['pending']),(1,1,2,['3','4']))

    def test_one_design_per_cluster(self):
        a=signflip([1.,1.,1.,1.])
        self.assertEqual(a['draws'],16)
        self.assertEqual(a['p_upper'],1/16)
        self.assertEqual(a['p_two'],2/16)
        self.assertEqual(signflip([1.,1.,1.,1.,0.,0.])['p_two'],a['p_two'])
        self.assertEqual(signflip([0.]*21)['method'],'sampled')
        self.assertEqual(signflip([0.]*21)['p_two'],1.)
        self.assertEqual(signflip([1.]+[0.]*19)['method'],'exact')

    def test_unequal(self):
        t=clusters((('a',5.),('a',-1.),('b',-3.)))
        self.assertEqual(t['low'],-3.)
        self.assertEqual(t['high'],2.)
        self.assertEqual(t['balanced'],-.5)
        self.assertEqual(t['interval'],[-3.,2.])
        self.assertEqual(t['signs']['p_upper'],.5)
        self.assertEqual(t['balanced_signs']['p_upper'],.75)


if __name__=='__main__':unittest.main()

