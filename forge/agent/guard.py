"""Binary miter regressions and conservative passthrough tests on synthetic inputs."""
import json,sys,time,datetime,os,resource,tempfile
from pathlib import Path
from dev import command,HERE


SAMPLES={
    'bidirectional':"""module top(input [7:0] a,b,input [2:0] sel, output reg [7:0] y);
always @* case(sel)
0:y=a+b;
1:y=a-b;
2:y=a<<b[2:0];
3:y=a>>b[2:0];
4:y=a<b;
5:y=a>=b;
6:y=$signed(a)<$signed(b);
7:y=$signed(a)>=$signed(b);
endcase
endmodule""",
    'overlap':"""module top(input [7:0] a,b,input p,q,output [7:0] x,y,z);
assign x=p ? a+b : a-b;
assign y=q ? a-b : a+b;
assign z={a==b,a<=b,a>b,$signed(a)<$signed(b),a[3:0]};
endmodule""",
    'carry':"""module top(input [7:0] a,b,input inv,cin,output [7:0] x,y);
assign x=a+(b^{8{inv}})+cin;
assign y=b+(a^{8{inv}})+1'b1;
endmodule""",
    'signed':"""module top(input signed [5:0] a,input signed [2:0] b,output signed [9:0] s,t,u,v,w,output [3:0] c);
assign s=a+b;
assign t=a-b;
assign u=a >>> b[1:0];
assign v=-b;
assign w=(a ^ b);
assign c={a>=b,a<=b,a>b,a<b};
endmodule""",
    'index':"""module top(input [0:6] a,input [11:5] b,output [7:1] c,output [2:8] d);
assign c=(a^b) | (a+7'd5);
assign d=(a-b)^b;
endmodule""",
    'shared_minmax':"""module top(input [4:0] a,b,input [1:0] sel,output reg [4:0] z);
always @* case(sel)
0:z=a<b?a:b;
1:z=a<b?b:a;
2:z=a|b;
default:z=a^b;
endcase
endmodule""",
    'shifts':"""module top(input [8:0] a,input [3:0] s,output [8:0] u,v,w,output [12:0] y);
assign u=9'b1 <<s;
assign v=9'b100000000 >>s;
assign w=a>>s;
assign y=$signed(a)>>>s;
endmodule""",
    'multiply':"""module top(input [4:0] a,b, output [9:0] p,q,r);
assign p=a*b;
assign q=a*10'd123;
assign r=$signed(a)*$signed(b);
endmodule""",
    'carry_tree':"""module top(input [13:0] x,output [4:0] cnt);
assign cnt="""+'+'.join(f'x[{i}]' for i in range(14))+""";
endmodule""",
    'parity':"""module top(input [8:0] x,output [8:0] y);
"""+'\n'.join(f'assign y[{i}] = ^x[8:{i}];' for i in range(9))+"""
endmodule""",
    'decode':"""module top(input [16:0] op,input [7:0] a,b,output reg [7:0] y);
always @* case (op)
17'h10:y=a&b;
17'h101:y=a|b;
17'h201:y=a^b;
17'h40a:y=a+b;
17'h481:y=a-b;
default:y=0;
endcase
endmodule""",
}
UNSUPPORTED={
    'stateful':'module top(input clk,d,output reg q); always @(posedge clk) q<=d; endmodule',
    'unknown':'module top(input d,output y); assign y=d?1:1\'bx; endmodule',
    'wide':'module top(input [31:0] a,b, output [63:0] y); assign y=a*b; endmodule',
}


def test(d,source,variant,safe):
    (d/'src.v').write_text(source)
    normalize='' if safe else 'setundef -zero;'
    command(['yosys','-q','-p',f'read_verilog src.v; proc; flatten; opt; {normalize} write_verilog -noattr gold.v'],d,5)
    _,elapsed=command([sys.executable,str(HERE/'rewrite.py'),'gold.v','top','gate.v','--variant',str(variant)],d,30)
    equal=(d/'gold.v').read_bytes()==(d/'gate.v').read_bytes()
    if safe:
        if not equal:raise AssertionError('unsupported input changed')
    else:
        if equal and variant!=1:raise AssertionError('no proposal')
        proof,_=command(['yosys','-p','''read_verilog gold.v
proc
rename top gold
read_verilog gate.v
proc
rename top gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0 -show-inputs -show-outputs'''],d,30)
        if 'SAT proof finished - no model found: SUCCESS!' not in proof:raise AssertionError('inconclusive')
    return elapsed,equal


if __name__=='__main__':
    start=time.monotonic()
    t0=datetime.datetime.now(datetime.timezone.utc).isoformat()
    logs=[]
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        for k,v in {**SAMPLES,**UNSUPPORTED}.items():
            for j in [1,2,3]:
                try:
                    elapsed,equal=test(Path(td),v,j,k in UNSUPPORTED)
                    logs.append({'case':k,'variant':j,'status':'unchanged' if equal else 'proved','infer_s':elapsed})
                except Exception as e:
                    print(k,j,e,flush=True)
                    logs.append({'case':k,'variant':j,'status':'error'})
    rr=resource.getrusage(resource.RUSAGE_CHILDREN)
    record=dict(start=t0,cpu_s=rr.ru_utime+rr.ru_stime,wall_s=time.monotonic()-start,peak_kib=rr.ru_maxrss,runs=logs)
    print(json.dumps(record))
    if any(r['status']=='error' for r in logs):sys.exit(1)
