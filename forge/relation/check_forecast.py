"""Zero potential must be bit-identical to ordinary beam decoding."""
from pathlib import Path
from forecast import Forecast,dispatch
from search import solve
from scalar_bridge import lift,axes
from build import Task
from operand import Policy,torch
from repair import Policy as Correction

def check():
    torch.set_num_threads(1)
    weights=Path(__file__).resolve().parents[1]/'weights'
    net=Correction(weights/'repair-reach-337.safetensors',Policy(weights/'c-coverage-222.safetensors'))
    requests=[]
    for n in range(4,9):
        mask,x=axes(n)
        for y in [(x[0]&x[1])^(x[2]|x[3]),x[0]^x[1]^x[2]^x[-1],
                  (x[0]&x[3])|(x[1]&x[2])]:
            item=lift(Task(x,y,mask,6),'copy')
            requests.append((item[0],6))
    for width in (1,4):
        options=dict(beam=width,extra=0,limit=6,batch=7)
        baseline=solve(requests,('contract',1,net),**options)
        assert dispatch(requests,('contract',1,net),**options)==baseline
        for mode in ('learned','confidence','arity','reverse','budget'):
            policy=Forecast(net,weight=0.,mode=mode)
            out=dispatch(requests,('contract',1,policy),**options)
            assert out==baseline
            assert policy.statistics['predictions']==sum(out[1])>0
            assert not net.net._forward_hooks
    try:Forecast(net,mode='unregistered')
    except ValueError:pass
    else:raise AssertionError('invalid mode')
    print('Five neutral priorities replayed ordinary beams and expansion counts at widths 1 and 4')

if __name__=='__main__':check()
