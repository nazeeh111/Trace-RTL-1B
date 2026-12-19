module gold(input [4:0] a,b,c, output [4:0] y);
assign y = b[0] ? a*b : a*c;
endmodule
