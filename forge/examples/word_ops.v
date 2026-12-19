module word_ops(
    input [15:0] a, b,
    input [2:0] opcode,
    output [15:0] result
);
    assign result = opcode == 3'd0 ? a + b :
                    opcode == 3'd1 ? a - b :
                    opcode == 3'd2 ? a & b :
                    opcode == 3'd3 ? a | b :
                    opcode == 3'd4 ? a ^ b :
                    opcode == 3'd5 ? {15'd0, a < b} :
                    opcode == 3'd6 ? a : b;
endmodule
