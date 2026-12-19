from general import *
from policy import fixtures,ranking
import unittest
from unittest.mock import patch

class General(unittest.TestCase):
    def test_refuse(self):
        src=next(fixtures())[1]
        for s,c in [(src,None),(src+b'// assume a','binary-2ns'),
                    (src.replace(b'input',b'inout'),'binary-2ns'),
                    (b'module p(input clk,reset,output reg y); always @(posedge clk) y<=reset; endmodule','binary-2ns')]:
            with tempfile.TemporaryDirectory() as t:
                d=Path(t)/'out'
                r=optimize_general(s,d,c)
                self.assertFalse(r['accepted'])
                self.assertEqual((d/'result.v').read_bytes(),s)

    def test_replay_failure(self):
        src=next(fixtures())[1]
        with tempfile.TemporaryDirectory() as t, patch('general.evaluate',side_effect=[dict(method='aig',gain=.1),ValueError('replay')]):
            d=Path(t)/'out'
            r=optimize_general(src,d,'binary-2ns',['aig'])
            self.assertFalse(r['accepted'])
            self.assertEqual((d/'result.v').read_bytes(),src)

    def test_selector(self):
        src=next(fixtures())[1]
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)/'out'
            r=optimize_general(src,d,'binary-2ns',ranking(src))
            self.assertTrue(r['accepted'],r)
            self.assertEqual(r['vectors'],512)
            self.assertEqual(r['best']['sha'],digest((d/'result.v').read_bytes()))
