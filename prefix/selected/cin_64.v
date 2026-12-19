module top(input [63:0] a,b, input cin, output [63:0] y);
assign y = a+b+cin;
endmodule
