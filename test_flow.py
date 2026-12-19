import tempfile,unittest
from unittest.mock import patch
from optimize import *
from flow import candidates
class Safety(unittest.TestCase):
    def test_default_and_unsupported(self):
        src=Path('example.v').read_bytes()
        for s,c in [(src,None),(src,'other'),(src+b'// assume a\n','binary-2ns'),
                    (b'module m(input clk,rst); always @(posedge clk) if(rst); endmodule','binary-2ns')]:
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)/'out'
                self.assertFalse(optimize(s,d,c)['accepted'])
                self.assertEqual((d/'result.v').read_bytes(),s)

    def test_failures(self):
        src=Path('example.v').read_bytes()
        fail={'equivalent':False}
        good={'equivalent':True,'gate':{'area':1},'gold':{'area':2}}
        for events in [[TimeoutError()],[fail],[dict(good,gate={'area':2})],[good,fail],[good,good]]:
            with tempfile.TemporaryDirectory() as tmp,patch('optimize.trial',side_effect=events),patch('optimize.recheck',side_effect=ValueError()):
                d=Path(tmp)/'out'
                self.assertFalse(optimize(src,d,'binary-2ns',1)['accepted'])
                self.assertEqual((d/'result.v').read_bytes(),src)

    def test_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'out'
            r=optimize(Path('example.v').read_bytes(),d,'binary-2ns')
            self.assertTrue(r['accepted'],r)
            self.assertEqual((d/'result.v').read_text(),candidates(5,'?')[1])
            self.assertEqual(r['recheck']['gate'],dict(area=57.456,slack_ns=1.37123))
            self.assertTrue((d/'3/witness.json').exists())
if __name__=='__main__': unittest.main()
