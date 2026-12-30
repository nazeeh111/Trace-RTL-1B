"""Fail-closed tests on the local API. No model required for failure injection."""
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch
import deploy as d

SRC=b'module t(input a, output y); assign y=a; endmodule\n'
BAD=b'module t(input a, output y); assign y=~a; endmodule\n'


class Check(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.d=Path(directory.name)
        self.args=dict(contract=d.CONTRACT,mapped_only=True)

    def rejected(self,path,**kw):
        dst=self.d/path
        out,note=d.optimize(SRC,'t',dst,**kw)
        self.assertEqual(out,SRC)
        self.assertEqual((dst/'result.v').read_bytes(),SRC)
        self.assertFalse(note['accepted'])
        self.assertEqual(note['result'],d.sha(SRC))
        self.assertEqual(json.loads((dst/'report.json').read_bytes()),note)
        return note['reason']

    def test_contract_scope(self):
        self.assertIn('contract',self.rejected('missing',mapped_only=True))
        self.assertIn('contract',self.rejected('wrong',contract='not the contract'))
        self.assertIn('platform',self.rejected('route',contract=d.CONTRACT))
        self.assertIn('platform',self.rejected('both',platform=self.d,**self.args))
        self.assertIn('proposal count',self.rejected('budget',attempts=4,**self.args))

    def test_no_overwrite(self):
        dst=self.d/'used'
        dst.mkdir()
        (dst/'result.v').write_bytes(b'previous')
        with self.assertRaises(FileExistsError):d.optimize(SRC,'t',dst,**self.args)
        self.assertEqual((dst/'result.v').read_bytes(),b'previous')

    def test_broken_install(self):
        with patch.object(d,'backend',side_effect=ImportError('missing model package')):
            self.assertIn('missing model package',self.rejected('bad',**self.args))

    def mock_proposal(self,src,top,path,*args):
        path.mkdir()
        record=dict(accepted=True,top=top,source=d.sha(src),result=d.sha(BAD),
                    contract=d.CONTRACT,benchmark=False,best_of_eight=True,require_route=False)
        (path/'result.v').write_bytes(BAD)
        (path/'report.json').write_bytes(d.packed(record))
        return BAD,record

    @patch.object(d,'backend')
    def test_unconfirmed_claim(self,backend):
        with patch.object(d,'propose',self.mock_proposal),\
             patch.object(d,'repeat',side_effect=ValueError('proof unavailable')):
            self.assertIn('proof unavailable',self.rejected('unverified',**self.args))
        with patch.object(d,'propose',self.mock_proposal),\
             patch.object(d,'repeat',return_value=(b'changed',{})):
            self.assertIn('inconsistent',self.rejected('changed',**self.args))

    def test_modified_reports(self):
        dest=self.d/'forged'
        _,e=self.mock_proposal(SRC,'t',dest)
        for key,v in [('result',d.sha(SRC)),('top','bad'),('source',d.sha(BAD)),
                      ('accepted',False),('contract',None),('benchmark',True),
                      ('require_route',True),('best_of_eight',False)]:
            with self.subTest(key=key):
                (dest/'report.json').write_bytes(d.packed(dict(e,**{key:v})))
                with self.assertRaisesRegex(ValueError,'invalid prior'):
                    d.check_proposal(SRC,'t',dest,d.CONTRACT,None)


if __name__=='__main__':unittest.main()
