"""Connect optional post-mapping training to the isolated construction API.

The selected policy may change the proposed RTL. It has no authority
over constraint handling, implementation, proof or the fallback path.
The same checkpoint identity serves both decoding sites.
"""
from pathlib import Path
from handoff import serialize,receive,boundary
from contextlib import contextmanager,redirect_stdout,ExitStack
from unittest.mock import patch
import json,sys,subprocess
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'holdout'))
from plans import digest,check,raw,confirm


def verify(file,h,limit):
    path=Path(file)
    check(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=limit and
          digest(path.read_bytes())==h,'changed checkpoint')


def identity(spec):
    body=spec.copy()
    for k in ('index','graphs'):body.pop(k)
    return digest(raw(body))


def checked(spec):
    check(set(spec)=={'index','delta','shift','scale','config','graphs','estimators'} and
          type(spec['shift'])==bool and spec['scale'] in (.5,0.,1.,1.5,-1.) and
          bool(spec['delta'])==bool(spec['index']) and type(spec['config']) is dict and
          len(spec['graphs'])==len(spec['estimators'])<=3,'bad extension')
    if spec['index']:
        verify(spec['index'],spec['delta'],1048576)
        check(Path(spec['index']).name=='index.json','wrong index name')
    else:check(not spec['shift'] and spec['scale']==1.,'missing continuation')
    check(bool(spec['delta'] or spec['config']) and
          bool(spec['graphs'])==(spec['config'].get('method')=='network'),'incomplete specification')
    for f,h in zip(spec['graphs'],spec['estimators'],strict=True):verify(f,h,4194304)
    return identity(spec)


def experiment(index=None,graph=(),config=None,scale=1.,shift=False):
    # The registered evaluation separately verifies this identity
    # against the frozen plan before the worker receives any circuit.
    paths=list(map(lambda f:Path(f).resolve(),graph))
    spec=dict(index=str(index.resolve()) if index else '',delta=digest(index.read_bytes()) if index else '',
              estimators=[digest(f.read_bytes()) for f in paths],graphs=list(map(str,paths)),
              scale=scale,shift=shift,config=config or {})
    checked(spec)
    return spec


@contextmanager
def backend(spec,kind):
    sys.path.insert(0,str(STUDY/'forest'))
    from programs import freeze,attach,definition,Config,solve,code
    from proposals import server,accelerated
    import gate_worker
    freeze()
    h=checked(spec)
    original=server.model
    base_code=server.code
    opts=dict(spec['config'])
    use_cuts=opts.get('method')=='cut4'
    if use_cuts:
        import programs,rivals
        opts['method']='default'
        def cut_order(requests,pools,default,method,critic,copies,top):
            check(method=='default' and critic is None and not top,'cut strategy')
            return rivals.order(requests,pools,default,4,copies)
    config=Config(**opts) if opts else None
    if config:config.validate()
    context=definition(spec['graphs'],spec['estimators'])
    def network(a):
        check(a.precision=='int8' and a.writer in ('current','off','permuted','parent'),
              'incompatible expert precision')
        actor=original(a)
        if spec['index']:
            # The training fingerprint covers the unextended V3 server.
            # Bind the wrapper separately in the protocol identity below.
            with patch.object(server,'code',base_code):
                attach(actor,Path(spec['index']).parent,expected=spec['delta'],
                       scale=spec['scale'],shift=spec['shift'])
        actor.model.metadata['policy_extension']=h
        return actor
    def construct(req,actor,beam,extra):
        return solve(req,actor,beam,extra,config,context,4 if kind=='word' else 1)
    stamp=rivals.code() if use_cuts else code()
    version=digest(raw([server.code(),code(),h,kind,stamp]))
    with ExitStack() as stack:
        stack.enter_context(patch.object(server,'model',network))
        stack.enter_context(patch.object(server,'code',lambda:version))
        stack.enter_context(accelerated())
        if use_cuts:stack.enter_context(patch.object(programs,'order',cut_order))
        if config is not None:
            stack.enter_context(patch.object(server.worker,'search',construct))
            stack.enter_context(patch.object(gate_worker,'search',construct))
        yield server,gate_worker



def stream():
    from types import SimpleNamespace
    payload=json.loads(sys.stdin.readline())
    args=payload['args']
    spec=payload['continuation']
    args['file']=Path(args['file'])
    check(1<=args['beam']<=3 and args['limit']==10 and args['extra']==0
          and args['cache']==96,'changed word budget')
    with backend(spec,'word') as (server,_):server.run(SimpleNamespace(**args))


@contextmanager
def solver(a,spec):
    args={k:getattr(a,k) for k in ('writer','precision','beam','limit','extra','cache')}
    args['file']=str(a.file)
    args['shards']=str(a.shards) if a.shards else None
    with subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'stream'],
          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        def receive():
            line=child.stdout.readline()
            check(bool(line),'circuit decoder unavailable')
            return json.loads(line)
        def send(obj):
            child.stdin.write(raw(obj)+b'\n')
            child.stdin.flush()
        def solve(tasks):
            if not tasks:return dict(out={},cpu=0.,stats={})
            check(len(tasks)<=512,'task cap')
            send(tasks)
            item=receive()
            check(set(item['out'])==set(tasks),'incomplete circuit search')
            return item
        try:
            send(dict(args=args,continuation=spec))
            header=receive()
            check(header['cfg']['policy']['policy_extension']==identity(spec),'wrong child')
            yield header,solve
        finally:
            child.stdin.close()
            check(child.wait()==0,'circuit decoder failed')


def run(kind,spec,data):
    checked(spec)
    key=identity(spec)
    confirm(data)
    if kind=='gate':
        with backend(spec,'gate') as (_,gate_worker):
            response=gate_worker.run(data)
            response['stats']['continuation']=key
    elif kind=='word':
        import word_worker
        sys.path.insert(0,str(STUDY/'whole'))
        import members
        with patch.object(members,'worker',lambda a:solver(a,spec)):
            items=word_worker.construct(data)
        for i in items:
            trace=i['trace']
            trace.setdefault('stats',{})['continuation']=key
        response=dict(result=items)
    else:raise ValueError('wrong decoder')
    checked(spec)
    return response


@contextmanager
def activate(spec,debug=False):
    import dispatch
    key=checked(spec)
    def submit(name,data):
        check(checked(spec)==key,'configuration changed')
        check(name in ('gate','word'),'bad subprocess selector')
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),name],
                input=serialize(dict(continuation=spec,data=data)),capture_output=True,timeout=3600)
        if debug and proc.returncode:sys.stderr.buffer.write(proc.stderr[:8192])
        check(proc.returncode==0,'cost-aware proposal failed ('+name+')')
        payload=json.loads(proc.stdout)
        if name=='gate':check(payload['stats']['continuation']==key,'gate backend')
        else:check(payload['result'] and all(z['trace']['stats']['continuation']==key for z in
                    payload['result']),'word backend')
        return payload
    with patch.object(dispatch,'worker',submit):yield


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='stream':stream()
    else:
        content=receive(json.load(sys.stdin))
        with redirect_stdout(sys.stderr):answer=run(mode,content['continuation'],content['data'])
        print(raw(answer).decode())
