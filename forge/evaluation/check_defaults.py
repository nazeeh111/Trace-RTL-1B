"""Default-only analysis may neither depend on assumptions nor hide storage."""
from defaults import Path,elaborate,grammar,tempfile
from proof import inspect_source

def test():
    source=b'''module select_bits #(parameter N = 5)(input [N-1:0] x, input en,output reg [N-1:0] out);
    always @(*) begin
        if (en) out = x ^ 5'd7;
        else out = x;
    end
    endmodule
    '''
    top='select_bits'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        a,first=elaborate(root/'first',source,top)
        b,second=elaborate(root/'second',source,top)
        assert (a,first)==(b,second) and first['simulation']['count']==64 and first['defaults']
        try:inspect_source(source,top,root/'local')
        except ValueError:pass
        else:raise AssertionError('lost parameter interface')
        for i,src in enumerate((source.replace(b'else out = x;',b''),source.replace(b'en,output',b'rst_n,output').replace(b'if (en)',b'if (rst_n)'),
                                source.replace(b'@(*)',b'@(x)'),source.replace(b'@(*)',b'@(posedge en)'),
                                source.replace(b'endmodule',b'initial assume(en); endmodule'),
                                source.replace(b'5\'d7',b'5\'bxxxxx'),source+b'//synopsys parallel_case')):
            try:elaborate(root/f'bad{i}',src,top)
            except ValueError:pass
            else:raise AssertionError('unsupported case '+str(i))
    print('Default parameters independently replayed, original protected, seven unsafe variants rejected')
if __name__=='__main__':test()
