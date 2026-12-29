"""Public intervention names and fixed budgets for multi-output construction."""
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
# Nominator, coupled writer, output selection, local policy for non-word cones.
# Every sparse intervention uses the same INT8 signed-literal decoder.
ARMS={
    'construct':('joint','current','shared','current'),
    'routedoff':('joint','off','shared','off'),
    'reroute':('joint','permuted','shared','permuted'),
    'originalff':('joint','parent','shared','parent'),
    'isolate':('joint','current','isolated','current'),
    'analyticpair':('joint','contract','shared','contract'),
    'sweeppair':('joint','sweep','shared','contract'),
    'priorpair':('common','current','shared','current'),
    'nophysics':('structure','current','shared','current'),
    'permuteprice':('shuffled','current','shared','current'),
    'coldstart':('random','current','shared','current'),
    'readout':('joint',None,'seed','contract'),
    'common':('common',None,'seed','contract'),
    'breadth':('wide',None,'seed','contract'),
    'fixedword':('fixed',None,'schedule','contract'),
    'compactword':('enumerate',None,'size','contract'),
    'local3':('none',None,'local','current'),
    'localbase':('none',None,'local','off'),
    'localflip':('none',None,'local','permuted'),
    'localprior':('none',None,'local','parent'),
    'localanalytic':('none',None,'local','contract'),
}
# All except the RESPONSE arms nominate the three outputs in one batch.
# The first slot pays construction for the batch. RESPONSE recomputes
# the prior in each round and pays that full cost every time.
RESPONSE={'respond':'adaptive','blindresponse':'open','rankresponse':'rerank',
          'smallresponse':'adaptive','fastresponse':'adaptive',
          'flipresponse':'adaptive','parentresponse':'adaptive','searchresponse':'adaptive'}
WORDS={
    'respond':('big','current','neural','current'),
    'blindresponse':('big','current','neural','current'),
    'rankresponse':('big','current','neural','current'),
    'smallresponse':('big','off','neural','off'),
    'flipresponse':('big','permuted','neural','permuted'),
    'parentresponse':('big','parent','neural','parent'),
    'searchresponse':('big','sweep','neural','contract'),
    'fastresponse':('none','none','neural','contract'),
    'visible':('big','current','neural','current'),
    'whole':('big','current','neural','current'),
    'dense':('big','off','neural','off'),
    'redirect':('big','permuted','neural','permuted'),
    'frozenff':('big','parent','neural','parent'),
    'spatial':('big','seed','neural','contract'),
    'direct':('none','none','neural','contract'),
    'nocorrect':('big','current','base','current'),
    'noplane':('big','current','rigid','current'),
    'uniform':('big','current','uniform','current'),
    'randomprice':('big','current','shuffle','current'),
    'nospatial':('big','current','rankonly','current'),
    'nolearn':('none','none','structural','contract'),
    'strongword':('none','none','prior','contract'),
    'strongsearch':('common','sweep','structural','contract'),
    'physicalsweep':('big','sweep','neural','contract'),
    'placed':('big','current','placed','current'),
}
ARMS.update(WORDS)
CEILING=dict(cap=60,submits=3,fixed='forward',head='rtl',style='free',reuse=True)
BUDGET=dict(beam=3,limit=10,extra=0,questions=18,inputs=8,cache=96,budget=6,seed=3159,
            precision='int8',mode=0,prior='quantized')
SPARSE=('current','permuted','parent','off')
WEIGHTS=('joint','structure','shuffled','random')


def digest(data):return sha256(data).hexdigest()
def raw(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def check(ok,note):
    if not ok:raise ValueError(note)


def version():
    names=['plans.py','word_worker.py','gate_worker.py','dispatch.py']
    files=[HERE/k for k in names]
    manifest=HERE/'sources.txt'
    files.extend([manifest,*[STUDY/k for k in manifest.read_text().splitlines()]])
    hashes={str(p.relative_to(STUDY)):digest(p.read_bytes()) for p in files}
    return digest(raw([hashes,ARMS,BUDGET,WORDS,CEILING,RESPONSE]))


def locate(arm,locations):
    check(arm in ARMS,'unknown method')
    nomination,solver,pick,control=ARMS[arm]
    needs={}
    def pin(key,path):
        f=Path(path).resolve()
        needs[key]=dict(path=str(f),sha=digest(f.read_bytes()))
    if nomination in WEIGHTS:pin('model',locations[nomination])
    if arm in WORDS:
        if arm in RESPONSE:pin('process',locations['process'])
        if nomination=='big':pin('readout',locations['big'])
        if pick not in ('prior','structural'):
            pin('model',locations['timing'])
            if pick!='rigid':pin('switch',locations['motion'])
            if pick!='base':pin('hazard',locations['hazard'])
    if control in SPARSE:
        folder=Path(locations['live'])
        pin('base',folder/'base.safetensors')
        if control in ('current','permuted'):pin('index',folder/'policy.safetensors')
        if control=='parent':
            pin('index',STUDY/'expert/results/sparse2/policy.safetensors')
    config=dict(arm=arm,variant=ARMS[arm],budget=BUDGET,code=version(),
                weights={k:v['sha'] for k,v in needs.items()})
    return config,needs


def confirm(info):
    cfg=info['config']
    arm=cfg['arm']
    check(raw(cfg['variant'])==raw(ARMS[arm]) and cfg['budget']==BUDGET and
          cfg['code']==version(),'stale program')
    needs=info['assets']
    check(set(needs)==set(cfg['weights']),'wrong assets')
    for name,v in needs.items():
        check(v['sha']==cfg['weights'][name]==digest(Path(v['path']).read_bytes()),'weight changed')
    return cfg,needs

