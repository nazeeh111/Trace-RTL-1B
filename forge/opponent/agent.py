"""Run public local generator baselines with fixed budgets and verified feedback.

No generated text is executed as code. The only interface is verbs.execute.
"""
from pathlib import Path
import argparse,hashlib,resource,os,sys,re,subprocess,time,json
from verbs import GRAMMAR,ROOT,ARCH,Compiler,motif,describe,emit
from screen import diagnostic,cpu
import torch

MODELS={'q35':'aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223',
        'q25':'cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046'}
MODELS['editor']=MODELS['q35']
VERSION='13524'
def sha(x):return hashlib.sha256(x).hexdigest()

def grammar(feedback,diverse=True):
    if not diverse:return GRAMMAR
    prior={t['program'].split()[0] for t in feedback if t['program'].strip() and not t.get('error','').startswith('counterexample ')}
    options=[name for name in ARCH if name not in prior]
    if not options:raise ValueError('architecture budget')
    choices=' | '.join('"edit " term' if k=='edit' else json.dumps(k) for k in options)
    return re.sub(r'(?m)^arch ::= .*','arch ::= '+choices,GRAMMAR)

def prompt(module,model,feedback,diverse=True):
    g=Compiler(module).run()
    form,hits=motif(g)
    setup="""Minimize Verilog cell area under 2ns, preserving all outputs. Write a synthesis program. Pick a generator then up to five ABC passes.
share = share arithmetic, prefix = parallel carries, planes = grouped muxes, merge = SAT recombine alternative implementations, edit EXPR = replace a repeated Boolean expression exactly.
Passes: dc2 syn2 balance factor rewrite rewriteall resub fraig dch skip.
Example: share dc2 balance rewrite
Only output the new program."""
    if diverse:
        setup=setup.replace('Example: share dc2 balance rewrite','Use a distinct generator on each trial.')
    task=describe(module)+f'. Initial AND graph {g.score()[0]} gates, depth {g.score()[1]}.'
    if form:task+=f'\nOptional edit motif ({len(hits)} uses) {form}.'
    if feedback:
        if any(t.get('error','').startswith('counterexample ') for t in feedback):
            task+='\nYou may repair an incorrect edit in response to a counterexample.'
        task+='\nObserved trials in square microns and ns. Improve on them. Do not repeat.'
        for row in feedback:
            a,s=row.get('area'),row.get('slack')
            msg=f'area {a:.2f} slack {s:+.3f}' if a is not None and s is not None else row.get('error','failed')
            task+='\n'+row['program']+' -> '+msg
    data=f'<|im_start|>system\n{setup}<|im_end|>\n<|im_start|>user\n{task}<|im_end|>\n<|im_start|>assistant\n'
    if model=='q35':data+='<think>\n\n</think>\n\n'
    return data

class Agent:
    def __init__(self,directory,model,seed=97,diverse=True):
        self.diverse=diverse
        self.model=model;self.seed=seed
        self.bin=Path(directory).resolve()/('llama-b'+VERSION)
        self.gguf=Path(directory).resolve()/(('q35' if model=='editor' else model)+'.gguf')
        with self.gguf.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=MODELS[model]:raise ValueError('model hash')
        self.env=dict(os.environ,LD_LIBRARY_PATH=str(self.bin)+':'+os.environ.get('LD_LIBRARY_PATH',''))
        self.cmd=str(self.bin/'llama-completion')
        r=subprocess.run([self.cmd,'--version'],env=self.env,capture_output=True,timeout=25)
        if b'commit f863e4313' not in r.stderr+r.stdout or r.returncode:raise ValueError('runtime version')

    def request(self,module,feedback):
        free=self.model=='editor'
        if free:
            import editor
            data=editor.prompt(module,feedback)
        else:data=prompt(module,self.model,feedback,self.diverse)
        seed=self.seed+len(feedback)
        argv=[self.cmd,'-m',str(self.gguf),'-ngl','0','-t','1','-tb','1','-c','1024','-n','60',
              '-no-cnv','--temp','0.18' if not feedback else '0.48','--seed',str(seed),
              '--no-warmup','--no-display-prompt','--simple-io','--color','off','--grammar',grammar(feedback,self.diverse),'-p',data]
        if free:
            # Discard the grammar, keeping seeds, hardware and budget fixed.
            argv[argv.index('-n')+1]='96'
            pos=argv.index('--grammar')
            del argv[pos:pos+2]
        t=cpu();w=time.monotonic()
        r=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=self.env,timeout=660)
        if r.returncode:raise ValueError('model runtime')
        text=r.stdout.decode(errors='replace').replace('[end of text]','').strip()
        perf=r.stderr.decode(errors='replace')
        def field(pattern):
            match=re.search(pattern,perf)
            return int(match[1]) if match else None
        receipt={}
        if free:
            receipt['completion_sha']=sha(text.encode())
            try:text=editor.parse(text)
            except ValueError:text=''
        return dict(**receipt,program=text,prompt=sha(data.encode()),seed=seed,prefill=field(r'prompt eval time.*?/\s*(\d+) tokens'),
                    generated=field(r'\s+eval time\s+=.*?/\s*(\d+) runs'),cpu=round(cpu()-t,5),wall=round(time.monotonic()-w,5),
                    maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

def main(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    bot=Agent(args.models,args.model,diverse=not args.repeat)
    for top in args.tops:
        src=(args.dev/(top+'.v')).read_bytes()
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        results=[]
        for i in range(args.attempts):
            path=args.out/f'{top}-{i+1}.json'
            if path.is_file():
                row=json.loads(path.read_text())
                if row['model']!=args.model or row['source']!=sha(src) or row.get('diverse',False)==args.repeat:raise ValueError('checkpoint')
            else:
                t=cpu()
                row=dict(model=args.model,source=sha(src),program='',diverse=not args.repeat)
                try:
                    row.update(bot.request(mod,results))
                    print(top,'request',row,flush=True)
                    result=emit(mod,top,row['program'])
                    path.with_suffix('.v').write_bytes(result)
                    row['proposal_cpu']=round(cpu()-t,4)
                    m=diagnostic(src,result,top,formal=True)
                    row.update(digest=sha(result),area=m.get('area'),slack=m.get('slack'),screen_cpu=m['cpu'],ok=m['ok'])
                    if not m['ok']:row['error']='proof or implementation failed'
                except (ValueError,subprocess.TimeoutExpired) as e:
                    row['error']=str(e) if isinstance(e,ValueError) else 'timeout'
                path.write_text(json.dumps(row,indent=2)+'\n')
            results.append(row)
            print(top,i+1,json.dumps(row),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dev','out','models'):p.add_argument(k,type=Path)
    p.add_argument('model',choices=MODELS)
    p.add_argument('tops',nargs='+')
    p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--repeat',action='store_true',help='allow generator repetition and supply the original example')
    main(p.parse_args())
