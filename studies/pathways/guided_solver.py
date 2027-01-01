"""Build an additional inference entry point from the pinned solver."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'forest'))
from record import generate,splice


def guidance():
    x=generate()
    q=(HERE/'plans.inc').read_text()
    x=splice(x,'struct Guided:View {',q+'\nstruct Guided:View {\n    PlanSet *hints=nullptr;')
    head,x=x.split('struct Guided:View {',1)
    x=splice(x,'            std::partial_sort(next.begin(),next.begin()+cap,next.end());',
       '            if(hints)hints->adjust(next,enabled);\n'
       '            std::partial_sort(next.begin(),next.begin()+cap,next.end());')
    x=splice(x,'                born[took]=apply(h,t);',
       '                if(hints)hints->take(h,took);\n'
       '                born[took]=apply(h,t);')
    x=splice(x,'            length=took;','            if(hints)hints->advance(took);\n            length=took;')
    x=splice(x,'int capture(int batch','int design(int mix,const U* intents,U* metrics,int batch')
    x=splice(x,'        q.sink=&sink;',
       '        q.sink=&sink;\n'
       '        if(mix< -512||mix>512||!intents||!metrics)return -8;\n'
       '        PlanSet hints;')
    mark='int design(int mix'
    prefix,x=x.split(mark,1)
    x=splice(x,'        if(ok)q.plan();',
       '        if(ok){\n'
       '            if(!hints.read(intents,q,mix,metrics))return -9;\n'
       '            q.hints=&hints;\n'
       '            q.plan();\n'
       '        }')
    x=splice(x,'        counts+=9;','        counts+=9;intents+=81;metrics+=2;')
    return head+'struct Guided:View {'+prefix+mark+x


if __name__=='__main__':print(guidance())
