"""Symmetric exclusions and independence of cached implementation replays."""
from pathlib import Path
from tempfile import TemporaryDirectory
import random,unittest
from route_panel import routed_pair,write,read,h
from fold_guard import invariant,masks

class Panel(unittest.TestCase):
    def test_duplicate_guard(self):
        rng=random.Random(113)
        for n in range(2,9):
            mask,_=masks(n)
            tables=[rng.getrandbits(1<<n) for _ in range(4)]
            tables[0]|=mask^int(tables[0]|tables[1]|tables[2]|tables[3])
            key=invariant(n,tables)
            for _ in range(20):
                order=rng.sample(range(n),n)
                flips=rng.randrange(1<<n)
                row=[sum(((k>>i)&1)<<j for j,i in enumerate(order))^flips for k in range(1<<n)]
                values=[sum(((channel>>k)&1)<<j for j,k in enumerate(row)) for channel in tables]
                rng.shuffle(values)
                self.assertEqual(invariant(n,values),key)
    def test_fresh_structural_names(self):
        from resynthesis import propose
        from audit import eqy
        from proof import inspect_source
        module=b'''module sample(input [7:0] tr_abc_0,input en,output y);
          wire _000_;
          assign _000_=tr_abc_0[0]&en;
          assign y=_000_^(&tr_abc_0[7:1]);
        endmodule
        '''
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            inspect_source(module,'sample',root/'source')
            for k in ('lut4','aig','simple'):
                candidate,info=propose(module,'sample',k)
                self.assertNotIn(b'_000_',candidate)
                self.assertIn(b'tr_abc_0',candidate)
                parent=root/k
                parent.mkdir()
                (parent/'spec.v').write_bytes(module)
                (parent/'candidate.v').write_bytes(candidate)
                eqy(parent,'sample')
                self.assertTrue((parent/'proof/PASS').is_file())
    def test_replays(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            dirs=[root/'a',root/'b']
            calls=[]
            for d in dirs:
                d.mkdir()
                (d/'spec.v').write_bytes(b'interface')
                (d/'original_mapped.v').write_bytes(b'mapped')
                ref=h(d/'original_mapped.v')
                spec=h(d/'spec.v')
                write(d/'audit.json',dict(verified=True,source='in',top='example',spec=spec,original_impl=dict(sha=ref)))
            def fake(src,out,platform,name,side,repair,targeted):
                calls.append(src)
                return dict(verified=False,top='example',input=name,spec=spec,side=side,source='in',mapped=ref,
                            density=.4,targeted=targeted,repair=repair,cpu=1.)
            def execute(paths=dirs,side=64):
                return routed_pair(root,'id',root,side,paths,'original','abc',ref,'in','example',spec,run=fake)
            one,c=execute()
            self.assertEqual(c,2.)
            self.assertEqual(calls,dirs)
            self.assertNotEqual(one[0]['key'],one[1]['key'])
            self.assertEqual(execute(),(one,0.))
            self.assertRaises(ValueError,execute,[dirs[0]]*2)
            self.assertEqual(execute(side=72)[1],2.)
            self.assertEqual(calls,dirs*2)
            item=root/'implementations'/(one[0]['key']+'.json')
            stale=read(item)
            stale['data']['verified']=True
            write(item,stale)
            self.assertRaises(ValueError,execute)
            (dirs[0]/'spec.v').write_bytes(b'other')
            self.assertRaises(ValueError,execute,dirs,80)

if __name__=='__main__':unittest.main()
