"""Add exact observation of retained paths to the existing solver."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'forest'))
from record import generate,splice


def tracking():
    x=generate()
    q=(HERE/'witness.inc').read_text()
    x=splice(x,'struct Guided:View {',q+'\nstruct Guided:View {\n    Witness *guide=nullptr;')
    head,x=x.split('struct Guided:View {',1)
    x=splice(x,'            std::partial_sort(next.begin(),next.begin()+cap,next.end());',
       '            if(guide)guide->adjust(pool.data(),length,t,next);\n'
       '            std::partial_sort(next.begin(),next.begin()+cap,next.end());')
    x=splice(x,'                born[took]=apply(h,t);',
       '                if(guide)guide->took(pool.data(),t,h,i);\n'
       '                born[took]=apply(h,t);')
    x=splice(x,'int capture(int batch','int paths(int reward,const J* witness,J* trace,int batch')
    x=splice(x,'        q.sink=&sink;',
       '        q.sink=&sink;\n'
       '        Witness teacher;\n'
       '        if(!teacher.init(n,witness,trace,reward))return -5;\n'
       '        q.guide=&teacher;\n'
       '        trace+=100;witness+=34;')
    return head+'struct Guided:View {'+x


if __name__=='__main__':print(tracking())
