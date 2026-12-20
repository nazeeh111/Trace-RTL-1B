"""Signed arithmetic and indexing must survive all independent front ends."""
from dialect import lexical,inherit
from optimize import inspect_source,certify,CONTRACT,optimize
from audit import audit,check_syntax
from pathlib import Path
import tempfile

def check():
    header=b'/* Header for module vote: compare lanes */\n\x60timescale 1ns / 10ps\n// sample\n'
    original=b'''module vote(input signed [7:4] a, input signed [2:5] b,
   input s, output signed [1:4] y, output lt);
   assign lt = a < b;
   assign y = s ? a : b;
endmodule
'''
    src=header+original
    model=b'''module vote(input signed [7:4] a,input signed [2:5] b,input s,
             output signed [1:4] y,output lt);
   assign y=(a & {4{s}}) | (b & {4{~s}});
   assign lt = a[7]!=b[2] ? a[7] : a[6:4]<b[3:5];
endmodule
'''
    candidate=inherit(src,model,False)
    assert candidate.startswith(header) and lexical(candidate)[1]==lexical(src)[1]
    assert not check_syntax(src)
    for b in [b'/* synthesis translate_off */', b'// synopsys full_case\n',b'/* assumption */',
              b'// pragma protect\n',b'/*\x60include "inc.v"*/',b'\x60ifdef M\n',
              b'\x60timescale 1ps/10ns\n',b'/* nested /* */',b'/* unclosed',
              b'// set_false_path\n',b'\x60default_nettype none\n']:
        try:lexical(b+original)
        except ValueError:pass
        else:raise AssertionError(b)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        m,_=inspect_source(src,'vote',d/'inspect')
        assert m['ports']['a']['signed'] and m['ports']['b']['upto']
        rec=audit(d/'good',src,candidate,'vote')
        assert rec.get('verified') and rec['sat'] and rec['eqy'] and rec['simulation']['exhaustive'],rec
        for i,(a,b,err) in enumerate([(b'1ns',b'10ns','timescale mismatch'),
                            (b'input signed',b'input','interface mismatch'),
                            (b'[2:5]',b'[5:2]','interface mismatch'),
                            (b'[1:4]',b'[4:1]','interface mismatch'),
                            (b' ? a[7] :',b' ? b[2] :','')]):
            rec=audit(d/f'reject{i}',src,candidate.replace(a,b),'vote')
            assert not rec['verified'] and err in rec['error'],rec
        print('signed, ascending and shifted ports verified on 512 vectors, five changes rejected')
if __name__=='__main__':check()

