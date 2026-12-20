"""Small deterministic checks for the gate policy and independent proof layers."""
import tempfile, sys, unittest
from pathlib import Path
import torch
for p in ('engine','pairs','agent','recover','backbone'):
    sys.path.append(str(Path(__file__).resolve().parent/p))
from build import Task,decode,verify
from network import Builder
from package import export,restore
from tutor import draw
from stream import features
from align import Arena,N
from complete import prove
from localcost import canonical
from audit import all_defined,frontend,check_protected,validate,check_syntax,parse_timing

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(654)
    def test_programs(self):
        t=Task((10,12),6,15,1)
        [s],_=decode([t],'entropy')
        self.assertTrue(verify(t,s))
        self.assertFalse(verify(t,([(0,1,0)],2,0)))
        self.assertFalse(verify(t,([(0,4,2)],2,0)))
        self.assertFalse(verify(t,([(0,1,0),(0,1,4)],3,0)))
    def test_counterexample(self):
        a=Arena(N)
        try:
            terms=list(range(2,2+N))
            k=a.gate({},terms[0],terms[1],True)
            site=[k,terms]
            self.assertIs(prove(a,site,([(0,1,4)],N,0)),False)
            witness=prove(a,site,([(0,1,0)],N,0))
            self.assertEqual(witness[0]^witness[1],witness[-1])
            self.assertNotEqual(witness[0]&witness[1],witness[-1])
        finally:a.close()
    def test_isolated(self):
        self.assertEqual(canonical(([(2,4,0),(3,5,4)],13,1)),[[[0,1,4]],12,1])
        self.assertRaises(ValueError,canonical,([(4,12,1)],12,0))
    def test_permutations(self):
        x,y,c,_,_=draw(36,7,1,48)
        p=[3,4,0,7,6,1,2,5]
        for n in (16,40):
            q=Builder(h=32,depth=2,triangle=True,features=n).eval()
            def matrix(x):
                z=q(torch.from_numpy(features(x,y,c,n))).view(7,8,8,5)
                return torch.maximum(z,z.transpose(1,2)[:,:,:,[0,2,1,3,4]])
            a=matrix(x)[:,p][:,:,p]
            b=matrix(x[:,p])
            torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-6)
    def test_quantized(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            model=Builder(h=32,depth=1,features=16).eval()
            torch.save(dict(config=dict(h=32,depth=1,features=16),step=0,weights=model.state_dict()),p/'fresh.pt')
            x=torch.rand(3,6,6,16)
            for i in (False,True):
                export(p/'fresh.pt',p/'weights.safetensors',i)
                m=restore(p/'weights.safetensors')
                z=m(x)
                self.assertTrue(torch.isfinite(z).all())
                if i:self.assertIsInstance(m.input,torch.ao.nn.quantized.dynamic.Linear)
                else:self.assertTrue(torch.equal(z,model(x)))
    def test_protected(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for port in ('clk','rst','reset_n','scan_en','test_mode'):
                iface=[(port,'input',1,0,0,0)]
                m={'ports':{port:{'bits':[2]},'out':{'bits':[3]}},'cells':{}}
                def check(flag):
                    (p/'spec_front.json').write_text(json.dumps({'modules':{'top':m}}))
                    check_protected(p,'spec','top',iface,flag)
                self.assertRaises(ValueError,check,False)
                check(True)
                m['cells']['dead']={'connections':{'A':[2]}}
                self.assertRaises(ValueError,check,True)
                m['cells']={}
                m['ports']['out']['bits']=[2]
                self.assertRaises(ValueError,check,True)
                m['ports']['out']['bits']=[3]
                iface[0]=(port,'output',1,0,0,0)
                self.assertRaises(ValueError,check,True)
    def test_each_output_must_be_defined(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            for expr,valid in [('a[2:0]',True),("a[1]?3'bx10:3'b010",False),
                               ("a[0]?a[2:0]:a[5:3]",True)]:
                src='module top(input [5:0] a,output b,output [2:0] y,output z); assign b=a[0]; assign y='+expr+'; assign z=^a; endmodule\n'
                (path/'spec.v').write_text(src)
                ports=frontend(path,'spec','top')
                if valid:all_defined(path,'spec','top',ports)
                else:self.assertRaises(ValueError,all_defined,path,'spec','top',ports)

    def test_rejections(self):
        for src in ['initial x=0','assume(y)','always @* y=a','assign y=1\'bx','\x60include "file"']:
            self.assertRaises(ValueError,check_syntax,('module top; '+src+'; endmodule').encode())
        for s in ['x\ncommand','top other','top;quit']:
            self.assertRaises(ValueError,validate,s)
        for bad in ['No paths found','worst slack INF','Warning: Error\nworst slack 1\nslack (MET)']:
            self.assertRaises(ValueError,parse_timing,bad,{})

if __name__=='__main__':unittest.main()
