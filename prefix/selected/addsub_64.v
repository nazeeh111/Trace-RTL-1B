module top(input [63:0] a,b, input sub, output [63:0] y);
assign y = sub ? a-b : a+b;
endmodule
