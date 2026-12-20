"""Positive and negative tests for restricted combinational processes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from audit import check_syntax,audit
from optimize import inspect_source,optimize,CONTRACT
from procedural import recognize

def check():
    src=b'''module demo(input [6:0] a,b, output reg gt,eq);
    always @(*) begin
      if (a>b) begin gt=1'b1;eq=0;end
      else begin gt=0;eq=(a==b);end
    end
    endmodule
'''
    ref=b'module demo(input [6:0] a,b, output gt,eq); assign gt=a>b; assign eq=a==b; endmodule\n'
    assert recognize(src) and check_syntax(src.replace(b'@(*)',b'@*'))
    assert not recognize(ref)
    negative=[src.replace(a,b) for a,b in [
        (b'@(*)',b'@(a)'),(b'@(*)',b'@(posedge a[0])'),(b'gt=0;',b'gt<=0;'),
        (b'gt=0;',b'gt=gt;'),(b'gt=0;',b''),(b'gt=0;',b"gt=1'bx;"),
        (b'gt=0;',b'gt=#1 0;'),(b'eq=(a==b);',b'// synthesis full_case\neq=(a==b);'),
        (b'gt=0;',b'assume (a);gt=0;'),(b'output reg',b'inout'),
        (b'[6:0]',b'[8:0]'),(b'gt=0;',b'gt=1; // synopsys translate_off\n'),
        (b'a,b',b'a,b,input reset'),(b'gt=0;',b'eq=gt;gt=0;')]]
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        inspect_source(src,'demo',d/'valid')
        for i,s in enumerate(negative):
            try:inspect_source(s,'demo',d/('bad%d'%i))
            except ValueError:pass
            else:raise AssertionError(('failed to reject',i))
            data,report=optimize(s,'demo',d/('kept%d'%i),weights='absent',contract=CONTRACT)
            assert data==s and not report['accepted']
        positive=audit(d/'audit',src,ref,'demo')
        assert positive['verified'] and positive['eqy'] and positive['sat'],positive
        assert positive['simulation']['exhaustive'] and positive['simulation']['count']==16384
        negative=audit(d/'negative',src,ref.replace(b'a>b',b'a<b'),'demo')
        assert not negative['verified']
        print('process proof and exhaustive replay passed, differing circuit rejected')

if __name__=='__main__':check()
