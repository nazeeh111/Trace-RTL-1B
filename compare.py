"""Replay fixed-budget decisions against the same precomputed proof and STA table."""
import sys,resource,statistics
from bench import *
from model import load,rank
rows=json.loads(Path('results/test.json').read_text())['rows']
def outcome(n,k):
    return next(r for r in rows if r['width']==n and r['action']==k)
def agent(path,n,order):
    vs=candidates(n,'?')
    prompt='Choose the smallest equivalent Verilog implementation meeting 2 ns. Return only its digit.\n'+vs[0]
    for k in range(1,4):
        prompt+=f"{k}: "+vs[k].split('assign ')[1].split(';')[0]+'\n'
    for k in order:
        row=outcome(n,k)
        prompt+=f"Attempt {k}: "+json.dumps(row.get('witness',row.get('gate')))+'\n'
    prompt='<'+'|im_start|>user\n'+prompt+'Choose an untried option.<|im_end|>\n<|im_start|>assistant\n'
    allowed=''.join(str(i) for i in [1,2,3] if i not in order)
    p=subprocess.run(['llama-cli','-m',str(path),'-t','4','-c','1024','-n','1','--temp','0','--seed','11','-no-cnv','--no-display-prompt','--grammar','root ::= ['+allowed+']','-p',prompt],capture_output=True,text=True,timeout=90,check=True)
    if p.stdout.strip() not in list(allowed): raise ValueError(repr(p.stdout))
    return int(p.stdout.strip())

def test(name,path=None):
    orders=[]
    t=time.monotonic()
    for n,o in designs('test'):
        if path:
            order=[]
            for i in range(2): order.append(agent(path,n,order))
        elif name=='rule': order=[1,2]
        elif name=='synthesis': order=[]
        else: order=rank(load('weights/'+name+'-q8.npz'),candidates(n,o)[0].encode())[:2]
        orders.append(order)
    result=dict(orders=orders,wall=time.monotonic()-t)
    for budget in [1,2]:
        gains=[max([0]+[outcome(n,k).get('gain',0) for k in order[:budget]]) for (n,o),order in zip(designs('test'),orders)]
        result[str(budget)]=dict(gains=gains,mean=statistics.mean(gains))
    print(name,result['1']['mean'],result['2']['mean'],orders,flush=True)
    return result

if __name__=='__main__':
    data={name:test(name) for name in ['synthesis','rule']+[f'{s}-{m}' for s in [11,23,37] for m in ['base','sft','area','ce','both']]}
    for f in sys.argv[1:]:
        data[Path(f).stem]=test('agent',f)
        r=resource.getrusage(resource.RUSAGE_CHILDREN)
        data['cumulative_agents']=dict(cpu_s=r.ru_utime+r.ru_stime,peak_kib=r.ru_maxrss)
        Path('results/scores.json').write_text(json.dumps(data,indent=2))
