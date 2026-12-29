"""Test protection, reconstruction and receipt handling without any upstream RTL."""
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import unittest,json
import panel
import dispatch
import recovery
import cohort


def unit(root,code):
    p=root/'check.v'
    p.write_bytes(code)
    return dict(files={'check.v':cohort.sha(code)}),dict(file='check.v',bytes=len(code)),dict(top='design')


class Contract(unittest.TestCase):
    raw=b'module design(input a,b,output y); assign y=a^b; endmodule\n'

    def test_ordered(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            info,item,cfg=unit(root,self.raw)
            cohort.source_controls(root,info,item,cfg)
            stage=root/'screen'
            stage.mkdir()
            proof=cohort.front(None,stage,root,info,item,cfg)
            cohort.save(stage/'report.json',dict(result=dict(proof=proof)))
            evidence=cohort.unconditional(stage,item,cfg,info)
            self.assertTrue(evidence['defined'] and evidence['unconditional'])
            self.assertEqual(evidence['spec'],cohort.sha(panel.unrestricted((stage/'shell.v').read_bytes())))
            (stage/'shell.v').write_bytes(b'changed')
            with self.assertRaises(ValueError):cohort.unconditional(stage,item,cfg,info)

    def test_raw_dependencies(self):
        for change in [b'// synopsys translate_off\n^ b\n// synopsys translate_on\n',
                       b'// synthesis full_case\n',b' assume ',b'\x60ifdef SYNTHESIS\n',
                       b'\x60include "../wrong.v"\n',b'\x60include PATH\n']:
            with self.subTest(change=change),TemporaryDirectory() as d:
                root=Path(d)
                args=unit(root,self.raw.replace(b'^b',change))
                with self.assertRaises(ValueError):cohort.source_controls(root,*args)

    def test_no_contract_or_protected_input(self):
        with TemporaryDirectory() as d:
            for j,(raw,allowed) in enumerate([(self.raw,None),
                    (self.raw.replace(b'b',b'clk'),dispatch.CONTRACT),
                    (self.raw.replace(b'b',b'reset_n'),dispatch.CONTRACT),
                    (self.raw.replace(b'a^b',b"1'bx"),dispatch.CONTRACT),
                    (self.raw.replace(b'assign',b'always @(posedge a)'),dispatch.CONTRACT)]):
                path=Path(d)/str(j)
                out,rec=dispatch.optimize(raw,'design',path,contract=allowed)
                self.assertFalse(rec['accepted'])
                self.assertEqual((out,(path/'result.v').read_bytes()),(raw,raw))

    def test_recovery_guard(self):
        # This is a typed unit fixture, never implementation evidence.
        src=self.raw
        result=src.replace(b'a^b',b'b^a')
        left=dict(area=8.,sha='before',constants={},met=False,slack=-.1,cec=True)
        right=dict(left,area=7.,sha='after',met=True,slack=.2)
        ports=[(x,'input' if x!='y' else 'output',1,0,0,0) for x in 'aby']
        saved=json.loads(json.dumps(dict(second=dict(interface=ports,impl=left))))
        record=dict(verified=True,source=cohort.sha(src),spec=cohort.sha(src),top='design',
            candidate=cohort.sha(result),mapping='abc',proof='direct',canonical=False,interface=ports,
            all_outputs_defined=True,sat=True,original_impl=left,result_impl=right,eqy=True,simulation=dict(count=8))
        self.assertEqual(recovery.certify(record,src,result,'design',False,saved,True),right)
        for k,bad in dict(verified=False,spec='',candidate='',sat=False,eqy=False,interface=list(reversed(ports)),
             all_outputs_defined=False,simulation=dict(count=0),result_impl=dict(right,cec=False),
             original_impl=dict(left,slack=.2),result_impl_changed=dict(right,slack=-.1)).items():
            changed=deepcopy(record)
            changed[k.removesuffix('_changed')]=bad
            with self.subTest(field=k),self.assertRaises(ValueError):
                recovery.certify(changed,src,result,'design',False,saved,True)


if __name__=='__main__':unittest.main()
