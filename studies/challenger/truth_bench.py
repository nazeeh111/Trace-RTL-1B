"""Create a self-checking SystemVerilog bench from synthetic truth tables.

Use the exact integer tables for each opcode. The direct serial reference
has none of the implementation's mask, carry or mapping transformations.
There is no dependency on the compiler in this small helper.
"""


def testbench(spec):
    width=spec['source']['width']
    op=spec['source']['m']
    rules=spec['truth_tables']
    if not (0<op<=12 and 1<=width<=32 and len(rules)==2**op):
        raise ValueError('bad truth-table dimensions')
    rows=[]
    for i,rule in enumerate(rules):
        if len(rule)!=5 or not all(type(x) is int and 0<=x<limit for x,limit in
                                zip(rule,(2,256,256,2,256),strict=True)):
            raise ValueError('bad opcode row')
        start,produce,carry,flag,finish=rule
        # The most significant bit holds the initial carry.
        bits=(start<<25)|(produce<<17)|(carry<<9)|(flag<<8)|finish
        rows.append(f"        {op}'d{i}: command = 26'h{bits:07x};")
    code="""// Run with either reference.v or proposal.v, one design at a time.
module tb;
  localparam W = WIDTH_BITS;
  localparam M = OPCODE_BITS;
  localparam N = M + 2*W;
  reg [N-1:0] x;
  wire [W-1:0] y;
  top dut (.x(x), .y(y));

  function automatic [W-1:0] expected(input [N-1:0] bits);
    integer i;
    reg [25:0] command;
    reg [7:0] emit, advance, last;
    reg state, flag;
    reg [2:0] index;
    begin
      case (bits[M-1:0])
RULES
        default: command = 26'bx;
      endcase
      {state, emit, advance, flag, last} = command;
      for (i=0; i<W; i=i+1) begin
        index = {state, bits[M+W+i], bits[M+i]};
        expected[i] = emit[index];
        state = advance[index];
      end
      if (flag) expected[0] = last[index];
    end
  endfunction

  integer command, trial, tests;
  reg [31:0] seed;
  reg [W-1:0] a, b;
  initial begin
    seed = 32'h60741d31;
    tests = 0;
    for (command=0; command<(1<<M); command=command+1) begin
      for (trial=0; trial<256; trial=trial+1) begin
        case (trial)
          0: begin a=0; b=0; end
          1: begin a='1; b=0; end
          2: begin a=0; b='1; end
          3: begin a='1; b='1; end
          4: begin a='1; b=1; end
          5: begin a=1; b='1; end
          6: begin a=1 << (W-1); b=a-1; end
          7: begin a=32'haaaaaaaa; b=~a; end
          default: begin
            a=$random(seed);
            b=$random(seed);
            if (trial%16 == 0) b=a;
          end
        endcase
        x={b,a,command[M-1:0]};
        #1;
        if (y !== expected(x))
          $fatal(1, "command %0d  a %h  b %h  expected %h  got %h",
                 command, a, b, expected(x), y);
        tests=tests+1;
      end
    end
    $display("PASS %0d vectors across %0d commands",tests,1<<M);
    $finish;
  end
endmodule
"""
    return code.replace('WIDTH_BITS',str(width)).replace('OPCODE_BITS',str(op)).replace(
                   'RULES','\n'.join(rows)).encode()

