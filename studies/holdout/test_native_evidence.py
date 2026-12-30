"""Evidence decisions are conservative even for small receipt changes."""
import unittest
from native_evidence import HERE,read,verify


class Native(unittest.TestCase):
    def setUp(self):
        self.x=read(HERE/'results/core01_1/native.json')
        self.s=next(r for r in read(HERE/'cases.json') if r['id']=='core01_1')

    def test_signed_measurement(self):
        v=verify(self.x,self.s)
        self.assertAlmostEqual(v['versus_best_mapped'],.39892839746712)
        self.assertEqual(v['slack'],.225582)
        self.assertFalse(self.x['executions'][0]['first'])
        self.assertEqual(self.x['executions'][0]['slot'],2)

    def test_proof(self):
        for field in ('sat','eqy','defined'):
            self.x['common']['proof'][field]=False
            with self.assertRaises(ValueError):verify(self.x,self.s)
            self.x['common']['proof'][field]=True

    def test_invalid_comparison(self):
        for side,r in self.x['common']['routed'].items():
            for k,v in [('electrical_violations',1),('slack',-.00001),('verified',False),
                    ('violations',1),('extraction',''),('cec',False),('mapped','a'*64),
                    ('targeted',True),('side',48),('density',.41),('repair',False)]:
                saved=r[k]
                r[k]=v
                with self.subTest(side=side,field=k):
                    with self.assertRaises(ValueError):verify(self.x,self.s)
                r[k]=saved

    def test_tie(self):
        r=self.x['common']['routed']
        r['candidate']['area']=r['comparator']['area']
        with self.assertRaises(ValueError):verify(self.x,self.s)

    def test_runner_up(self):
        self.x['common']['selected']='abc'
        with self.assertRaises(ValueError):verify(self.x,self.s)


if __name__=='__main__':unittest.main()
