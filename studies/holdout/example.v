module ArithmeticExample(
  input [15:0] a,
  input [15:0] b,
  input [2:0] op,
  output [15:0] y,
  output zero
);
  assign y = (op == 3'd0) ? (a + b) :
             (op == 3'd1) ? (a - b) :
             (op == 3'd2) ? (a ^ b) :
             (op == 3'd3) ? (a & b) :
             (op == 3'd4) ? (a | b) :
             (op == 3'd5) ? (a << b[3:0]) :
             (op == 3'd6) ? (a >> b[3:0]) : a;
  assign zero = ~|y;
endmodule
