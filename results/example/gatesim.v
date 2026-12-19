module gate(input [4:0] a,b,c, output [4:0] y);
assign y = a*(b[0] ? b : c);
endmodule
