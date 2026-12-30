"""Price the exact product of a *fixed* signed-binary program.

The programmer wires may fan out across replicas. Wires descended from
either data bit are distinct. Share a polarity converter once per wire.
The binary cell cover is exhaustive within these restrictions and does
not model multi-input cells or ABC rewriting.
"""
from record import read,splice


def generate():
    s=read('expert/phase.cpp','cc513a99869903765a892c51379c25c7b80fd1e234fbb3749cff6ee07054c9a4')
    s=splice(s,'int* output;',"""int* output;
    int copies;
    unsigned varying=3;
    int units(unsigned bits)const{
        return __builtin_popcount(bits)+(copies-1)*__builtin_popcount(bits&varying);
    }
    int mult(int t)const{return (varying>>(n+t)&1U)?copies:1;}""")
    for x in ['active^inv','needed^inv']:s=splice(s,'__builtin_popcount('+x+')','units('+x+')')
    s=splice(s,'level+lib[cell+b]','level+mult(t)*lib[cell+b]')
    s=splice(s,'floor[t+1]+low','floor[t+1]+mult(t)*low')
    s=splice(s,'if(n<1||n>20||d<0||d>10)return 0;',"""if(n<2||n>12||d<0||d>10||copies<1||copies>64)return 0;
        for(int t=0;t<d;t++){
            int i=gate[t*3],j=gate[t*3+1];
            if(i<0||j<=i||j>=n+t)return 0;
            if(varying&((1U<<i)|(1U<<j))) varying|=1U<<(n+t);
        }""")
    s=splice(s,'int phases(int b,','int shared_phases(int copies,int b,')
    return splice(s,'lib,src+2,out};','lib,src+2,out,copies};')


if __name__=='__main__':print(generate())
