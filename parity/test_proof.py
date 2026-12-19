from optimize_ecc import *
import unittest
class Contract(unittest.TestCase):
    def test_unknown(self):
        src=b'module top(input clock, output reg q); always @(posedge clock) q<=~q; endmodule'
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/'out'
            self.assertFalse(optimize(src,d,'binary-2ns')['accepted'])
            self.assertEqual((d/'result.sv').read_bytes(),src)

    def test_corrupt(self):
        m={'ports':{'data_i':{'bits':[2,3],'direction':'input'},'data_o':{'bits':[2,3,4],'direction':'output'}},
           'cells':{'c':{'type':'$_XOR_','connections':{'A':[2],'B':[3],'Y':[4]}}}}
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'circuit.json'
            def check():
                f.write_text(json.dumps({'modules':{'top':m}}))
                prove(f,'top',2,[3])
            check()
            for kind in ['$_AND_','$_XNOR_']:
                m['cells']['c']['type']=kind
                with self.assertRaises(ValueError):check()
            m['cells']['c']['type']='$_XOR_'
            m['cells']['c']['connections']['A']=[3]
            with self.assertRaises(ValueError):check()
if __name__=='__main__':unittest.main()
