"""Revalidate the rebuilt cohort before exposing the wider normalized parser."""
from pathlib import Path
import argparse,hashlib,json,sys

HERE=Path(__file__).resolve().parent
KIT=HERE/'cpu'
frozen=HERE.parent/'forge/evaluation'
sys.path.insert(0,str(frozen))
from lock import verify
sys.path.insert(0,str(KIT))
from fingerprint import fingerprint

# Broad functional strata, assigned by module name and declared role.
# The original collection supplies unit names and repository provenance.
GROUPS={
    'integer ALU':'IntALU ibex_alu scr1_pipe_ialu wally_alu',
    'shift':'Shifter aq_left_shift_64 execute_shift',
    'floating point':'aq_fadd_double_cmp_max aq_fadd_double_round aq_fadd_double_special aq_fadd_shift_sub_h_double aq_fdsu_denorm_shift aq_vfmau_lza_double wally_fmaalign wally_negateintres',
    'address':'aq_iu_addr_gen execute_offset',
    'memory':'wally_subwordread',
    'decode':'aq_idu_id_decd e203_exu_decode ifu_compress_ctl scr1_pipe_idu',
    'control':'decode_ready write_stack write_string'
}
FAMILY={s:k for k,v in GROUPS.items() for s in v.split()}

def require(test,why):
    if not test:raise ValueError(why)
def digest(path):
    require(path.is_file() and not path.is_symlink(),path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(file):return json.loads(file.read_bytes())
def save(file,data):
    if file.exists():require(read(file)==data,'conflicting file '+file.name)
    else:file.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')

def cohort(root):
    for line in (KIT/'SHA256SUMS').read_text().splitlines():
        code,name=line.split('  ')
        require(digest(KIT/name)==code,name)
    sources=read(KIT/'sources.json')
    plan=read(KIT/'candidates.json')
    locked=read(KIT/'lock.json')
    prior=read(KIT/'prior.json')
    require(sorted(locked['accepted'])==sorted(FAMILY) and len(FAMILY)==25,'cohort')
    for repo,src in sources.items():
        for file,h in src['files'].items():require(digest(root/'raw'/repo/file)==h,file)
    seen={k:{q[k] for q in prior.values() if k in q} for k in ['sha256','tree','sim']}
    rows=[]
    for n,q in sorted(locked['accepted'].items()):
        repo=q['repo']
        require(repo==plan[n]['repo'],n)
        require(digest(root/'front'/(n+'.ys'))==q['front'],n)
        for ext,h in q['files'].items():require(digest(root/'designs'/(n+'.'+ext))==h,n)
        proof=root/'proofs'/(n+'.txt')
        require('SAT proof finished - no model found: SUCCESS!' in proof.read_text(),n)
        aig=(root/'designs'/(n+'.aag')).read_text()
        sig=fingerprint(aig)
        sig['sha256']=digest(root/'raw'/repo/plan[n]['units'][-1])
        require(sig==q['fingerprint'],n)
        for k,values in seen.items():
            require(sig[k] not in values,n+' duplicate '+k)
            values.add(sig[k])
        _,_,i,state,o,a=aig.splitlines()[0].split()
        require(int(state)==0,n)
        rows.append(dict(id=n,top=n,file='designs/'+n+'.v',group='CPU',family=FAMILY[n],
                         repository=sources[repo]['origin'],benchmark=True,sha256=q['files']['v'],
                         upstream=plan[n]['top'],source_sha256=sig['sha256'],
                         input_bits=int(i),output_bits=int(o),aig_and=int(a)))
    require(len({r['repository'] for r in rows})==8,'repositories')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    print('commitment',verify()['identity'])
    cases=cohort(args.root)
    save(args.root/'cases.json',cases)
    save(HERE/'cpu-cases.json',cases)
    registry=frozen/'normalized.json'
    current=read(registry) if registry.exists() else []
    for row in cases:
        entry=dict(top=row['top'],sha256=row['sha256'])
        if entry not in current:
            require(not registry.exists(),'unregistered input '+entry['top'])
            current.append(entry)
    save(registry,current)
    print('Registered',len(cases),'units',sum(r['aig_and'] for r in cases),'AIG ANDs')
