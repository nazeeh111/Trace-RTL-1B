"""Reject altered public observations without invoking any EDA tool."""
from unittest.mock import patch
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_layouts as checker


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline=checker.archive(checker.DEST,False,True)

    def alter(self,path,keys,value,drop=False):
        read=checker.read
        touched=[]
        def corrupt(f):
            v=read(f)
            if f==checker.DEST/path:
                touched.append(path)
                target=v
                for k in keys[:-1]:target=target[k]
                if drop:target.pop(keys[-1])
                else:target[keys[-1]]=value
            return v
        with patch.object(checker,'read',corrupt),self.assertRaises((ValueError,KeyError)):
            altered=checker.archive(checker.DEST,False,True)
            checker.compare(altered,self.baseline)
        self.assertTrue(touched)

    def test_timing_equivalence_and_physical(self):
        p=Path('arm56dual')/checker.AMBER/'suppress.bk'/'abc'/'1.json'
        for fields,value in [
                (('proof','eqy'),False),(('proof','sat'),False),(('proof','all_outputs_defined'),False),
                (('proof','original_impl','slack'),-.1),(('proof','result_impl','cec'),False),
                (('proof','result_impl','sha'),'f'*64),(('candidate','violations'),1),
                (('candidate','electrical_violations'),1),(('original','slack'),-.01),
                (('candidate','extraction'),'0'*64),(('candidate','routed.def'),'0'*64),
                (('candidate','routed.v'),'0'*64),(('candidate','side'),67),
                (('candidate','area'),9999.),(('candidate','repair'),False),
                (('candidate','reload_buffers'),False),(('candidate','targeted'),True)]:
            with self.subTest(fields=fields):self.alter(p,fields,value)
        self.alter(p,('candidate','cec'),None,True)

    def test_rescue(self):
        q=Path('rvx56recover')/checker.RVX/checker.PROBE/'abc'
        self.alter(q/'0.json',('proof','eligible'),True)
        self.alter(q/'readback.json',('readback_sat',),False)

    def test_unrouted_screen(self):
        p=Path('am56carry')/(checker.AMBER+'.json')
        item=checker.read(checker.DEST/p)
        g=item['actions']['select.sk']['graph']
        self.alter(p,('metrics',g,'slack'),1.5)


if __name__=='__main__':unittest.main()
