module tb;
reg [4:0] a,b,c;
wire [4:0] x,y;
gold g(a,b,c,x);
gate h(a,b,c,y);
integer i;
initial begin
for(i=0;i<32768;i=i+1) begin
{a,b,c}=i; #1;
if ((^x === 1'bx) || x !== y) $fatal(1);
end
$display("PASS %d",i);
end
endmodule
