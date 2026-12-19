import tempfile
from optimize import *
with tempfile.TemporaryDirectory() as td:
    for i,(contract,src) in enumerate([
        (False,b'module x(input a,output b);assign b=~a;endmodule'),
        (True,b'module x(input clk,d,output reg q);always @(posedge clk)q<=d;endmodule'),
        (True,b'module x(input a,output b);assume(a);assign b=a;endmodule'),
        (True,b'module x(input a, output b);assign b=missing;endmodule'),
        (True,b'module x(input [1:0] a,output b);assign b=a[0]&a[1];endmodule')]):
        d=Path(td)/str(i)
        r=optimize(src,d,'x',nangate45_2ns=contract)
        assert not r['accepted'] and (d/'result.v').read_bytes()==src,r
        print(i,r['reason'])
