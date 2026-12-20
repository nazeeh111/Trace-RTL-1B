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
        (b'[6:0]',b'[256:0]'),(b'gt=0;',b'gt=1; // synopsys translate_off\n'),
        (b'a,b',b'a,b,input reset'),(b'gt=0;',b'eq=gt;gt=0;')]]
    # A wider process needs an independently generated driver proof.
    wide=b'''module sample(input [15:0] a,b, input [2:0] op, input trace_tmp_1, output reg [15:0] y, output reg k);
      always @* begin
         k = 0;
         case (op)
            3'd0,3'd1: begin y = a+b; k = (a>b); end
            3'd2: if (trace_tmp_1) y = a; else y = b;
            default: y = a ^ b;
         endcase
         if (op[2] && trace_tmp_1) y = a & b;
      end
    endmodule
'''
    expected=b'''module sample(input [15:0] a,b, input [2:0] op, input trace_tmp_1, output [15:0] y, output k);
      assign y = (op[2] && trace_tmp_1) ? a & b :
                 (op < 2) ? (a+b) : (op == 2) ? (trace_tmp_1 ? a : b) : (a^b);
      assign k = (op < 2) && (a>b);
    endmodule
'''
    from procedural import translation
    assert translation(src)==b'' and translation(ref) is None
    lowered=translation(wide)
    assert b'trace_tmp_2' in lowered and b'always' not in lowered
    for a,b in [(b'default: y = a ^ b;',b''),(b'k = 0;',b''),(b'k = 0;',b'k <= 0;'),
                (b'k = 0;',b'k = y;'),(b'endcase',b'default: y = a; endcase'),
                (b'always @*',b'always @(a)'),(b'a+b;',b'a+z;'),(b'case (op)',b'casex (op)'),
                (b"3'd0",b"3'bx00"),(b'k = 0;',b'k = 0; // synthesis translate_off\n')]:
        try:translation(wide.replace(a,b))
        except ValueError:pass
        else:raise AssertionError((a,b))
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
        print('process proof and exhaustive replay passed, differing circuit rejected',flush=True)
        inspect_source(wide,'sample',d/'wider')
        rec=audit(d/'wide',wide,expected,'sample')
        assert rec.get('verified') and rec.get('process',{}).get('sat') and rec['eqy'],rec
        assert rec['process']['defined'] and not rec['simulation']['exhaustive']
        assert rec['simulation']['count']>=4096
        from structured import prove
        from audit import setup
        q=d/'broken'
        setup(q)
        (q/'spec.v').write_bytes(wide)
        faulty=lowered.replace(b'a + b',b'a - b')
        assert faulty!=lowered
        try:prove(q,'sample',faulty,rec['interface'])
        except ValueError:pass
        else:raise AssertionError('faulty translation accepted')
        print('wide control and arithmetic proof, simulation and driver fault check passed')

if __name__=='__main__':check()
