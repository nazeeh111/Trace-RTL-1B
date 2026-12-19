"""Build a portable binary memory-check block from explicit parity supports."""
def module(name,n,masks):
    import re
    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]{0,100}',name):
        raise ValueError('plain module identifier required')
    if not 8<=n<=128 or not 5<=len(masks)<=12 or not all(0<x<1<<n for x in masks):
        raise ValueError('unsupported parity matrix')
    s=f'module {name} (\n  input [{n-1}:0] data_i,\n  output logic [{n+len(masks)-1}:0] data_o\n);\n'
    s+=f'  always_comb begin : p_encode\n    data_o[{n-1}:0] = data_i;\n'
    for j,x in enumerate(masks):s+=f"    data_o[{n+j}] = ^(data_i & {n}'h{x:x});\n"
    return s+'  end\nendmodule : '+name+'\n'

if __name__=='__main__':
    import sys
    print(module(sys.argv[1],int(sys.argv[2]),[int(s,0) for s in sys.argv[3:]]),end='')
