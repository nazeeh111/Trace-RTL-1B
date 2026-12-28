"""Independently audit the measured, postselected processor constructions.

Without arguments, this checks the public signed-off facts and joins.
With --compare, also require a fresh reconstruction to agree. This is a
receipt verifier. Run reproduce.sh to obtain new proofs and layouts.
"""
from pathlib import Path
import argparse,hashlib,json,sys,math
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'forge'))
from physical import consistent

CASES=HERE.parent/'independent/cases.json'
DEST=HERE/'results/layout'
AMBER='extra01_a23_alu'
RVX='extra03_rvx_core_alu'
PROBE='steady.static.bk.high3'
SCREENS={AMBER:'am56carry',RVX:'rvx55'}
CHOICES={'arm56route':(AMBER,'static.bk',68),'arm56dual':(AMBER,'suppress.bk',68),
         'rvx56route':(RVX,PROBE,74),'rvx56recover':(RVX,PROBE,74)}
# Historical incomplete runs are preserved separately. No recreation
# of either debugging failure is required of a fixed implementation.
PAST=('rvx56defined','rvx56export')


def check(v,note):
    if not v:raise ValueError(note)


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()


def read(f):
    check(f.is_file() and not f.is_symlink(),'receipt')
    return json.loads(f.read_bytes())


def archive(root,install,history):
    def item(path):
        v=read(root/path)
        if install:
            f=DEST/path
            f.parent.mkdir(exist_ok=True,parents=True)
            if f.exists():check(read(f)==v,'different public observation')
            else:f.write_bytes(raw(v)+b'\n')
        return v
    cases={q['id']:q for q in read(CASES)}
    cues={}
    for ident,name in SCREENS.items():
        x=item(Path(name)/(ident+'.json'))
        check(x['cfg']['source']==cases[ident]['sha256'] and x['seal']==sha(raw(x['actions'])),
             'screen identity')
        check({t['graph'] for t in x['actions'].values()}==set(x['metrics']),'incomplete screen')
        cues[ident]=x
    results={}
    for label in (*CHOICES,*(PAST if history else ())):
        ident,tag,side=CHOICES.get(label,(RVX,PROBE,74))
        d=Path(label)/ident/tag/'abc'
        repeats=[item(d/(str(j)+'.json')) for j in range(2)]
        rec=cues[ident]
        act=rec['actions'][tag]
        measured=rec['metrics'][act['graph']]
        check(repeats[0]['meta']==repeats[1]['meta'],'repeats changed settings')
        evidence={}
        times=[0.,0.,0.]
        for j,v in enumerate(repeats):
            info=v['meta']
            plan=info['program']
            q=v['proof']
            times[0]+=q['cpu']
            check(v['done'] and info['side']==side and info['reference']=='abc' and
                info['source']==q['source']==rec['cfg']['source'] and plan['tag']==tag and
                plan['graph']==act['graph'] and plan['candidate']==act['text'] and
                plan['configuration']==rec['cfg'] and plan['bdd']==act['proof'],'wrong inputs')
            if label in ('rvx56route','rvx56defined'):
                why='specaig failed' if label=='rvx56route' else 'invalid readback'
                check(not q['verified'] and why in q['error'] and 'candidate' not in v,'failure was waived')
                evidence=dict(error=why,accepted=False)
                continue
            check(all(q[k] for k in ('verified','sat','eqy','canonical','all_outputs_defined')) and
                q['mapping']=='abc' and q['top']==cases[ident]['top'] and
                plan['candidate']==q['candidate'] and q['simulation']['count']==(4328 if ident==RVX else 4096),'source proof')
            base,trial=q['original_impl'],q['result_impl']
            check(trial['sha']==measured['sha'] and trial['area']==measured['area'] and trial['slack']==measured['slack'] and
                 trial['area']<base['area'] and trial['met'] and trial['slack']>=0 and
                 base['cec'] and trial['cec'],'mapping')
            rescue=ident==RVX
            check(q['timing_rescue']==rescue and q['eligible']!=rescue and
                  base['met']!=rescue and (base['slack']<0)==rescue,'reference timing')
            if rescue:
                y=item(d/'readback.json')
                check(y['defined'] and y['readback_sat'] and y['spec']==q['spec'] and
                      y['top']==q['top'],'unproved conversion')
            for ix,src in enumerate(('original','candidate'),1):
                f=v[src]
                times[ix]+=f['cpu']
                if label=='rvx56export':
                    check(not f['verified'] and 'No such file' in f['error'],'unexpected debugging outcome')
                    continue
                check(f['verified'] and f['meets'] and f['side']==side and f['input']==src and
                     f['density']==.40 and f['repair'] and f['reload_buffers'] and not f['targeted'] and
                     f['source']==q['source'] and f['spec']==q['spec'] and f['top']==q['top']
                     and f['mapped']==(base if ix==1 else trial)['sha'],'layout join')
            if label=='rvx56export':
                evidence=dict(error='missing input for layout',accepted=False)
                continue
            current=dict(qualified=not rescue,rescue=rescue,program=plan['candidate'],
                        technology=info['setup'],simulation=q['simulation']['digest'],
                        values=[[t['area'],t['slack']] for t in (base,trial,v['original'],v['candidate'])],
                        netlists=[[v[k][f] for f in ('mapped','routed.v','routed.def','extraction',
                                  'placement_slack')] for k in ('original','candidate')])
            if j:check(evidence==current,'different proof or layout')
            evidence=current
        if 'error' not in evidence:check(consistent(*repeats),'inconsistent pair')
        evidence['seconds']=[round(x,4) for x in times]
        results[label]=evidence
    for k,v in cues.items():
        results[k]=dict(programs=len(v['actions']),distinct=len(v['metrics']),source=v['cfg']['source'],
                       sha=v['seal'],cpu=v['cpu'],
                       measurements={h:[t[k] for k in ('area','slack','met','sha')]
                                     for h,t in v['metrics'].items()})
    return results


def compare(data,original):
    for k,v in data.items():
        for field,x in v.items():
            if field not in ('cpu','seconds'):check(original[k][field]==x,'changed '+k+' '+field)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--install',type=Path)
    group.add_argument('--compare',type=Path)
    a=parser.parse_args()
    current=archive(a.install or a.compare or DEST,bool(a.install),not a.compare)
    if not a.install:compare(current,archive(DEST,False,True))
    for k,v in current.items():
        print(k,v.get('values',v.get('error',v.get('distinct'))),v.get('seconds',v.get('cpu')))

