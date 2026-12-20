"""Conservative decisions for rejected inputs, checkpoint replays and routes."""
from local import export,replay,CONTRACT
from match import rank,original,manifest
from physical import comparable,consistent,extraction
from proof import digest
from pathlib import Path
from argparse import Namespace
import tempfile,copy,json,unittest

class Gate(unittest.TestCase):
    def test_unverified_retains_every_byte(self):
        src=b'module demo(input a, output y);\r\n assign y=a;\r\nendmodule\r\n'
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            for j,kw in enumerate(({},dict(contract='guess'),dict(contract=CONTRACT,attempts=0),
                                   dict(contract=CONTRACT,attempts=4),dict(contract=CONTRACT,benchmark=True))):
                code,info=export(src,'demo',d/str(j),**kw)
                self.assertEqual(code,src)
                self.assertFalse(info['accepted'])
                self.assertEqual(info['result'],digest(src))
            code,info=replay(src,'demo',d/'0',d/'again',contract=CONTRACT)
            self.assertFalse(info['accepted'])
            self.assertEqual(code,src)
            with self.assertRaises(FileExistsError):export(src,'demo',d/'0')
            original(d/'unsupported','abc',src,'trace','ineligible',True)
            self.assertEqual((d/'unsupported/result.v').read_bytes(),src)
    def test_final_receipt_failure_keeps_source(self):
        from unittest.mock import patch
        import optimize
        src=b'module demo(input a, output y); assign y=a; endmodule\n'
        new=src+b'\n'
        write=optimize.write
        def failed(path,report):
            if report.get('accepted'):raise OSError('synthetic storage failure')
            write(path,report)
        with tempfile.TemporaryDirectory() as folder:
            proposer=object.__new__(optimize.Proposer)
            proposer.meta={'type':'inverse-v1'}
            dest=Path(folder)/'trial'
            with (patch.object(optimize,'write',failed),
                  patch.object(optimize,'inspect_source',return_value=({},False)),
                  patch.object(optimize.Proposer,'condition',return_value=object()),
                  patch.object(optimize,'generate',return_value=(new,{})),
                  patch.object(optimize,'certify',return_value={'accepted':True,'reason':'test'})):
                proposer.scorer=proposer.prices=None
                with self.assertRaisesRegex(OSError,'synthetic storage failure'):
                    optimize.optimize(src,'demo',dest,contract=CONTRACT,weights=proposer)
            self.assertEqual((dest/'result.v').read_bytes(),src)
            self.assertFalse(json.loads((dest/'report.json').read_text())['accepted'])
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            q=d/'in'
            q.mkdir()
            (d/'out.v').write_bytes(b'sentinel')
            request=[dict(id='unit',file='../out.v',benchmark=False,sha256=digest(b'sentinel'))]
            args=Namespace(cases=d/'cases.json',input=q,only=None)
            args.cases.write_text(json.dumps(request))
            with self.assertRaises(ValueError):manifest(args)
            (q/'link.v').symlink_to(d/'out.v')
            request[0]['file']='link.v'
            args.cases.write_text(json.dumps(request))
            with self.assertRaises(ValueError):manifest(args)
    def test_program(self):
        # Exercise the import order of the actual CLI, including both
        # the word decoder and the independent graph intervention policy.
        from models import Models
        model=Models()
        top='demo'
        module=dict(ports=dict(a=dict(bits=list(range(2,10)),direction='input'),
                  z=dict(bits=[10],direction='output')),
                  cells={'inner':dict(type='$reduce_or',parameters={},
                                      connections={'A':list(range(2,10)),'Y':[10]})})
        cfg=dict(method='intervention',value='typed',pair='operand-early',int8=True,sites=16,abc=0,input_abc=0)
        out,trace=model.propose(cfg,module,top,[])
        self.assertTrue(out.startswith(b'module demo('))
        self.assertTrue(trace['stats'])
    def test_word_and_gate_data(self):
        from models import Models
        import arbitrate,bank,learn,cells
        from lift import corpus as words
        self.assertIs(learn.read,words.read)
        self.assertIs(cells.read,words.read)
        self.assertIsNot(bank.read,words.read)
        self.assertTrue(callable(bank.identity))
        self.assertEqual(len(arbitrate.signature()),64)
        # This exercises both a word model and the assessment of a
        # correction head without requiring the large expert download.
        engine=Models()
        cfg=dict(method='assemble',word='word3000',pair='wide-scratch-327',
                 correction='repair-preview-reach-337')
        self.assertEqual(set(engine.prepare(cfg)),{'word','pair'})
    def test_verified_duplicates(self):
        from unittest.mock import patch
        import match
        with tempfile.TemporaryDirectory() as d:
            memo={}
            def call(src=b'a',candidate=b'b',top='test',cache=memo):
                return match.bench_trial(d,'run',src,candidate,top,True,{'request':'ref'},cache,['one',2])
            valid=dict(verified=True,eligible=True,accepted=True)
            with patch.object(match,'trial',return_value=valid) as audit:
                self.assertEqual(call(),(valid,None))
                self.assertEqual(call(),(valid,['one',2]))
                self.assertEqual(call(src=b'c'),(valid,None))
                self.assertEqual(call(top='another'),(valid,None))
                self.assertEqual(call(cache=None),(valid,None))
                self.assertEqual(audit.call_count,4)
            for missing in [dict(verified=False),dict(valid,accepted=False)]:
                with patch.object(match,'trial',return_value=missing) as audit:
                    for i in range(2):self.assertEqual(call(candidate=b'd'),(missing,None))
                    self.assertEqual(audit.call_count,2)

    def test_selection(self):
        src=b'a'
        first=dict(index=1,accepted=False,verification=dict(area=5,slack=-.1))
        other=dict(index=2,accepted=True,candidate=digest(b'b'),verification=dict(area=6,slack=.2,saved=.4))
        last=dict(index=3,accepted=True,candidate=digest(b'c'),verification=dict(area=6,slack=.4,saved=.4))
        baseline=dict(area=10,slack=.3)
        self.assertEqual(rank([first],src,baseline)['result'],digest(src))
        self.assertEqual(rank([first,last,other],src,baseline)['selected'],2)
    def test_synthesis_portfolio(self):
        from physical_comparison import winner,MAPS
        refs={key:dict(area=2.,slack=.5,valid=True,verified=True,mapping=key) for key in MAPS}
        self.assertEqual(winner(refs),'abc')
        refs['map']['area']=1.5
        refs['twice'].update(valid=False,slack=-.04,area=1.2)
        self.assertEqual(winner(refs),'map')
        for k,v in [('verified',False),('area',0.),('area',float('nan')),('slack',-.1),('mapping','abc')]:
            with self.assertRaises(ValueError):winner(dict(refs,map=dict(refs['map'],**{k:v})))
        del refs['twice']
        with self.assertRaises(ValueError):winner(refs)
    def test_route(self):
        spef=b'*SPEF "ieee 1481-1999"\n*DATE "today"\n*D_NET *1 0.072\n'
        self.assertEqual(extraction(spef),extraction(spef.replace(b'today',b'tomorrow')))
        self.assertNotEqual(extraction(spef),extraction(spef.replace(b'072',b'073')))
        with self.assertRaises(ValueError):extraction(spef+spef)
        row=dict(top='demo',source='original',spec='abc',input='original',mapped='dead',
                area=185.,slack=.2,side=64,density=.4,repair=True,targeted='guarded',sizing_sha='s',
                verified=True,cec=True,meets=True,violations=0,electrical_violations=0,
                extraction=extraction(spef),tie_pins=0,reload_buffers=True,placement_slack=[.1,.2])
        row.update({'routed.v':'a','routed.def':'b'})
        second=dict(row,area=170.,input='candidate',mapped='beef')
        pair=dict(original=row,candidate=second)
        self.assertTrue(comparable(row,second))
        self.assertTrue(consistent(pair,copy.deepcopy(pair)))
        for k,v in dict(area=186.,slack=-.1,side=72,density=.5,verified=False,cec=False,meets=False,
                        sizing_sha='other',electrical_violations=1,violations=1,source='edited',error='unknown').items():
            self.assertFalse(comparable(row,dict(second,**{k:v})),k)
        for key in ('mapped','routed.v','routed.def','extraction','placement_slack','slack','area'):
            changed=copy.deepcopy(pair)
            changed['candidate'][key]=.1
            self.assertFalse(consistent(pair,changed),key)

if __name__=='__main__':unittest.main()
