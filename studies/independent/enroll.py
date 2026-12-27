"""Cross-check proof receipts and enroll exactly their normalized shell hashes.

Only use on an independently rebuilt directory of trusted benchmark inputs.
The registry widens a parser, never the accepted behavior or timing contract.
"""
from rebuild_panel import (read,require,ROOT,STUDIES,ROSTER,Path,save,sha,identity,name,
                           fingerprint,acquire,argparse,pretty)
from qualification import screen
import math


def entries(rows):
    return [dict(top=r['top'],sha256=r['sha256']) for r in rows]


def validate(folder):
    units=read(ROOT/'units.json')
    sources=read(ROOT/'sources.json')
    acquire(folder,sources,False)
    design=read(folder/'cases.json')
    panel=read(folder/'eligibility.json')
    require(len(panel)==len(ROSTER),'missing exclusions')
    cases={q['id']:q for q in design}
    require(len(cases)==len(design),'duplicate identifiers')
    actual=[]
    seen=set()
    ledger=[]
    for j,(item,rec) in enumerate(zip(ROSTER,panel,strict=True)):
        key=name(j,item)
        home=folder/'screen'/key
        receipt=read(home/'report.json')
        stamp=identity(j,item,key,sources,units)
        require(receipt['stamp']==rec['stamp']==stamp,'wrong trial')
        for k,v in receipt['result'].items():
            require(rec[k]==v,'receipt disagreement')
        for field in ('cpu','wall'):
            elapsed=receipt['cost'][field]
            require(math.isfinite(elapsed) and elapsed>=0,'invalid front-end cost')
        row=dict(id=key,**receipt['cost'])
        if 'reason' in rec:
            require(key not in cases and rec['reason'],'unaccounted exclusion')
            if 'proof' in rec:require(rec['matches'] and rec['reason']=='duplicate screen','malformed overlap')
            ledger.append(dict(row,reason=rec['reason']))
            continue
        ev=rec['proof']
        r=cases[key]
        top=ev['top']
        require(ev['defined'] is True and ev['sat'] is True,'unproved behavior')
        require(r['repository']==item['project'] and r['group']==item['group'] and
                r['source_sha256']==sources[item['project']]['files'][item['file']],'provenance')
        require(r['benchmark'] is True and r['id']==key and r['file']=='inputs/'+key+'.v'
                and r['top']==top==units[key]['top'],'changed shell')
        for f in ('input_bits','output_bits','aig_and'):require(r[f]==ev[f],'source statistics')
        src=(home/'shell.v').read_bytes()
        require(sha(src)==r['sha256']==ev['sha256'] and (folder/r['file']).read_bytes()==src,'wrong bytes')
        for file in ('input','shell'):
            data=read(home/(file+'.json'))['modules'][top]
            require(screen(data)==ev['interface'],'interface or protection changed')
        defined=(home/'defined.txt').read_bytes()
        proof=(home/'miter.txt').read_bytes()
        require(defined.count(b'Import any_undef constraint')==1 and
                defined.count(b'SAT solving finished - no model found.')==1 and
                proof.count(b'SAT proof finished - no model found: SUCCESS!')==1,'missing SAT record')
        require(ev['fingerprint_flow'] in ('logic','mapped'),'unknown fingerprint flow')
        if ev['fingerprint_flow']=='mapped':
            checked=(home/'signature_proof.txt').read_bytes()
            require(checked.count(b'SAT proof finished - no model found: SUCCESS!')==1,'signature proof')
            row['signature_proof']=sha(checked)
        require(fingerprint((home/'logic.aag').read_text())==ev['signature'],'signature drift')
        identity_keys={('raw',r['source_sha256']),('raw',ev['sha256']),('raw',ev['translation']),
                       *ev['signature'].items()}
        require(not seen.intersection(identity_keys),'overlap')
        seen.update(identity_keys)
        actual.append(r)
        ledger.append(dict(row,defined=sha(defined),miter=sha(proof),aig=sha((home/'logic.aag').read_bytes())))
    require(actual==design,'case order')
    save(folder/'front-costs.json',ledger)
    return design


def register(folder,append=False):
    cases=validate(folder)
    files=('cases.json','eligibility.json','additional.json')
    registry=STUDIES.parent/'forge'/'evaluation'/'normalized.json'
    expected=entries(read(STUDIES/'cpu-cases.json')+read(STUDIES/'parameter-cases.json'))
    complete=expected+entries(cases)
    require(len(expected)==36 and len({r['sha256'] for r in complete})==len(complete),'ambiguous input')
    if append:
        cpu_cases=[r for r in cases if r['group']=='CPU']
        require(cases[:len(cpu_cases)]==cpu_cases,'inconsistent screening order')
        require(read(registry) in (expected,expected+entries(cpu_cases),complete),'unrecognized registry')
        for file in files:save(ROOT/file,read(folder/file))
        if read(registry)!=complete:
            temp=registry.with_suffix('.independent')
            with temp.open('xb') as out:out.write(pretty(complete))
            temp.replace(registry)
    for f in files:require(read(ROOT/f)==read(folder/f),'benchmark changed')
    require(read(registry)==complete,'registry changed')
    print('verified',len(cases),'of',len(ROSTER),'normalized units')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--append',action='store_true')
    args=p.parse_args()
    register(args.folder.resolve(),args.append)
