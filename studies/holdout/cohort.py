"""Reconstruct, prove, fingerprint and enroll the fixed processor cohort.

The repository contains hashes and receipts only. Use a new directory
outside the checkout. Only reviewed, locally reconstructed subjects can
appear in the public cases manifest. All 42 decisions must be present.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
sys.path.insert(0,str(STUDIES/'independent'))
from rebuild_panel import (read,front,tools,checked,MAX_AUX,URL,save,sha,raw,pretty,os,sys,shutil,
                      require,bounds,subprocess,time,cpu,Path,tempfile,argparse,re,fingerprint)
from qualification import screen
from boundary import examine
from urllib.request import urlopen
import hashlib
import gc


SUBJECTS=HERE/'subjects.json'
ROSTER=read(SUBJECTS)
ROSTER_SHA='d1129da1062955ab108f051eef9328d47da9791ebb278ecc438f8684bb6236b1'
INDEPENDENT=STUDIES/'independent'
OLD=[STUDIES/'cpu-cases.json',STUDIES/'parameter-cases.json',INDEPENDENT/'cases.json']
FULL=tuple(r['id'] for r in ROSTER)


def verify_roster():
    require(sha(SUBJECTS.read_bytes())==ROSTER_SHA,'unexpected roster')
    require(len(set(FULL))==len(ROSTER)==42 and len({r['project'] for r in ROSTER})==27,'sample')
    previous={p['repository'].lower() for f in OLD for p in read(f)}
    records={}
    for r in ROSTER:
        project=checked(r['project'])
        require(project.lower() not in previous,'prior repository')
        require(len(project.split('/'))==2 and re.fullmatch(r'[0-9a-f]{40}',r['commit']),'repository')
        require(0<r['bytes']<=MAX_AUX and checked(r['file']),'file')
        require(r['commit']==records.setdefault(project,r['commit']),'mixed revisions')
    return records


def code():
    files=[Path(__file__),HERE/'families.py',SUBJECTS,INDEPENDENT/'rebuild_panel.py',
             INDEPENDENT/'qualification.py',INDEPENDENT/'boundary.py',STUDIES/'cpu/fingerprint.py']
    return sha(raw({str(p.relative_to(STUDIES)):sha(p.read_bytes()) for p in files}))


def configuration(folder):
    sources=read(folder/'sources.json')
    units=read(folder/'units.json')
    repos=verify_roster()
    require(set(sources)==set(repos) and set(units)==set(FULL),'incomplete roster')
    for r in ROSTER:
        item=units[r['id']]
        spec=sources[r['project']]
        if 'exclude' in item:
            require(item['exclude'] and not set(item).intersection({'top','support','units'}),'exclusion')
            continue
        require(item.get('top') and spec['license'] and spec['review'] and
                r['file'] in spec['files'],'unreviewed specification')
        require(set(item)<={'top','sv','include','support','units','family','review'},'unregistered option')
    return sources,units


def acquire(root,sources,online):
    known=verify_roster()
    for project,item in sources.items():
        require(project in known,'unknown project')
        for file,digest in item['files'].items():
            dest=root/'raw'/project/checked(file)
            require(dest.resolve().is_relative_to(root) and not dest.is_symlink(),'unsafe destination')
            require(re.fullmatch('[0-9a-f]{64}',digest),'digest')
            if not dest.is_file():
                require(online,'missing reconstruction input')
                address=URL+project+'/'+known[project]+'/'+file
                with urlopen(address,timeout=90) as stream:data=stream.read(MAX_AUX+1)
                require(0<len(data)<=MAX_AUX and sha(data)==digest,'upstream verification')
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open('xb') as f:f.write(data)
            require(0<dest.stat().st_size<=MAX_AUX and sha(dest.read_bytes())==digest,'local source verification')


def request(r,sources,units):
    plan=units[r['id']]
    files=sources[r['project']]['files']
    required=[r['file'],*plan.get('units',[]),*plan.get('support',[])]
    info={f:files[f] for f in required if f in files}
    return dict(id=r['id'],cohort=ROSTER_SHA,frontend=code(),recipe=sha(raw([r,plan,info])))


def source_controls(inputs,info,item,cfg):
    # Audit supplied units as well as the translated top. Translation can
    # erase directives or inactive branches before a front-end sees them.
    for rel in [item['file'],*cfg.get('units',()),*cfg.get('support',())]:
        path=inputs/checked(rel)
        data=path.read_bytes()
        require(sha(data)==info['files'][rel],'dependency hash')
        require(not re.search(rb'(?i)\b(?:translate_(?:off|on)|synthesis_off|synthesis_on|full_case|parallel_case)\b',
                              data),'unsupported source directive')
        syntax=re.sub(rb'//[^\r\n]*|/\*.*?\*/',b' ',data,flags=re.S)
        require(not re.search(rb'(?i)(?:\b(?:assume|restrict|force|release|bind)\b|\$(?:readmem\w*|fopen|system)\b|`(?:ifdef|ifndef|elsif)\s+(?:SYNTHESIS|YOSYS|FORMAL)\b)',
                              syntax),'environment-dependent source')
        for inc in re.finditer(rb'`include\b([^\r\n]*)',syntax):
            selected=re.fullmatch(rb'\s*"([a-zA-Z0-9_/+.:-]+)"\s*',inc[1])
            require(selected,'nonliteral include')
            path=Path(selected[1].decode())
            require(not path.is_absolute() and '..' not in path.parts,'external include')


def unconditional(folder,item,cfg,info):
    proof=read(folder/'report.json')['result']['proof']
    case=dict(top=cfg['top'],source_sha256=info['files'][item['file']],sha256=proof['sha256'])
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        check=examine(folder,Path(stage),item,case,cfg,info)
    require(check['defined'] and check['unconditional'] and check['interface']==sha(raw(proof['interface'])),
            'unverified ordered behavior')
    return check


def gather(root,sv,sources,units,ids):
    require(set(ids)<=set(FULL),'unknown subject')
    for item in ROSTER:
        key=item['id']
        if ids and key not in ids:continue
        t=cpu()
        wall=time.monotonic()
        dest=root/'screen'/key
        record=dest/'report.json'
        stamp=request(item,sources,units)
        if record.is_file():
            require(read(record)['stamp']==stamp,'inconsistent checkpoint')
            continue
        dest.mkdir(exist_ok=True,parents=True)
        cfg=units[key]
        if 'exclude' in cfg:
            result=dict(reason=cfg['exclude'])
        else:
            repo=item['project']
            inputs=root/'raw'/repo
            try:
                source_controls(inputs,sources[repo],item,cfg)
                first=front(sv,dest,inputs,sources[repo],item,cfg)
                with tempfile.TemporaryDirectory(dir=dest) as folder:
                    second=front(sv,Path(folder),inputs,sources[repo],item,cfg)
                require(first==second and first['sat'] and first['defined'],'inconsistent translation')
                result=dict(proof=first)
            except ValueError as e:
                result=dict(reason=str(e)[:120])
        save(record,dict(stamp=stamp,result=result,cpu=cpu()-t,wall=time.monotonic()-wall))
        print(key,result.get('reason','repeated proof'),round(cpu()-t,3),flush=True)


def seen_before(prior):
    from families import training,code as version
    seen={}
    def note(k,v):
        for name,sig in v.items():seen.setdefault(('raw' if name=='sha256' else name,sig),k)
    for g in (read(STUDIES/'cpu/prior.json'),read(INDEPENDENT/'additional.json')):
        for ident,v in g.items():note(ident,v)
    for k,v in read(STUDIES/'cpu/lock.json')['accepted'].items():note(k,v['fingerprint'])
    for f in OLD:
        for r in read(f):
            for k in ('sha256','source_sha256'):
                if k in r:note(r['id'],{'raw':r[k]})
    for row in read(INDEPENDENT/'eligibility.json'):
        if 'proof' in row:
            proof=row['proof']
            note(row['stamp']['id'],dict(proof['signature'],raw=proof['translation']))
    known=training()
    record=read(prior)
    require(record['version']==version() and record['training']==sha(raw(known)),'family library')
    require(set(record['prior'])=={r['id'] for f in OLD for r in read(f)},'missing prior inputs')
    for h,ident in known.items():note(ident,{'operation':h})
    for ident,tags in record['prior'].items():
        for t in tags:note(ident,{'operation':t})
    return seen


def evidence(dest,r):
    ev=r['proof']
    src=(dest/'shell.v').read_bytes()
    require(ev['sha256']==sha(src) and ev['sat'] is True and ev['defined'] is True,'changed shell')
    for file in ('input','shell'):
        m=read(dest/(file+'.json'))['modules'][ev['top']]
        require(screen(m)==ev['interface'],'port contract changed')
    original=(dest/'defined.txt').read_bytes()
    miter=(dest/'miter.txt').read_bytes()
    require(original.count(b'Import any_undef constraint')==1 and
           original.count(b'SAT solving finished - no model found.')==1,'source undefined')
    require(miter.count(b'SAT proof finished - no model found: SUCCESS!')==1,'normalization failed')
    f=(dest/'logic.aag').read_bytes()
    require(fingerprint(f.decode())==ev['signature'],'different logic')
    receipt=dict(defined=sha(original),miter=sha(miter),graph=sha(f))
    require(ev['fingerprint_flow'] in ('mapped','logic'),'unrecognized fingerprint recipe')
    if ev['fingerprint_flow']=='mapped':
        test=(dest/'signature_proof.txt').read_bytes()
        require(test.count(b'SAT proof finished - no model found: SUCCESS!')==1,'different signature')
        receipt['signature_proof']=sha(test)
    return src,receipt



def finalize(root,sources,units,prior,source_dir):
    from families import profile
    seen=seen_before(prior)
    original=set(seen)
    table=[]
    cases=[]
    costs=[]
    dest=root/'inputs'
    dest.mkdir(exist_ok=True)
    for r in ROSTER:
        key=r['id']
        repo=r['project']
        cfg=units[key]
        folder=root/'screen'/key
        receipt=read(folder/'report.json')
        ident=request(r,sources,units)
        require(receipt['stamp']==ident,'wrong record')
        entry=dict(stamp=ident,**receipt['result'])
        row=dict(id=key,cpu=receipt['cpu'],wall=receipt['wall'])
        if 'proof' in entry:
            order=folder/'ordered.json'
            check=sha(raw([ident,entry['proof']]))
            if not order.exists():
                t=cpu()
                tick=time.monotonic()
                try:
                    values=dict(boundary=unconditional(folder,r,cfg,sources[repo]))
                except ValueError as exc:
                    values=dict(reason='ordered boundary: '+str(exc)[:112])
                save(order,dict(check=check,result=values,cpu=cpu()-t,wall=time.monotonic()-tick))
            record=read(order)
            require(record['check']==check,'different boundary')
            entry.update(record['result'])
            row.update(ordered_cpu=record['cpu'],ordered_wall=record['wall'])
        if 'boundary' in entry:
            src,logs=evidence(folder,entry)
            ev=entry['proof']
            require(ev['top']==cfg['top'],'changed specialization')
            require(entry['boundary']['unconditional'] and entry['boundary']['defined']
                    and entry['boundary']['interface']==sha(raw(ev['interface'])),'unverified boundary')
            raw_digest=sources[repo]['files'][r['file']]
            keys=[('raw',raw_digest),('raw',ev['translation']),('raw',ev['sha256']),*ev['signature'].items()]
            operation=profile(src,ev['top'])
            keys.extend(('operation',s) for s in operation)
            entry.update(operations=operation,checks=logs)
            common={k:seen[k,h] for k,h in keys if (k,h) in seen}
            if common:
                entry.update(reason='overlap',matches=common)
            else:
                target=dest/(key+'.v')
                if not target.exists():
                    with target.open('xb') as f:f.write(src)
                require(not target.is_symlink() and src==target.read_bytes(),'wrong deployed bytes')
                cases.append(dict(id=key,group=r['category'],family=cfg.get('family',repo),repository=repo,
                      benchmark=True,file='inputs/'+target.name,source_sha256=raw_digest,
                      **{k:ev[k] for k in ('top','sha256','input_bits','output_bits','aig_and')}))
            for k,h in keys:seen.setdefault((k,h),key)
        else:require(entry.get('reason'),'missing exclusion')
        table.append(entry)
        costs.append(row)
        print(key,entry.get('reason','qualified'),entry.get('matches',{}),flush=True)
        gc.collect()
    save(root/'eligibility.json',table)
    save(root/'cases.json',cases)
    save(root/'costs.json',costs)
    save(root/'exclusions.json',dict(earlier=len(original),signature=sha(raw(sorted(original))),
                labels=len(seen),roster=ROSTER_SHA,subjects=len(ROSTER),selected=len(cases)))
    for file in ('cases.json','eligibility.json','exclusions.json'):
        if (source_dir/file).is_file():
            require(read(root/file)==read(source_dir/file),'published receipt does not reproduce')
    print('qualified',len(cases),'of',len(table),flush=True)


def main(a):
    verify_roster()
    if a.check:
        print('roster',ROSTER_SHA,'frontend',code())
        return
    require(a.root and a.root.resolve().is_relative_to(STUDIES.parent) is False,'keep source outside checkout')
    folder=a.root.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    sv=tools(a.sv)
    files=a.manifests.resolve()
    sources,units=configuration(files)
    acquire(folder,sources,a.online)
    gather(folder,sv,sources,units,a.only or [])
    if a.only:return
    finalize(folder,sources,units,a.previous or files/'previous.json',files)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?')
    p.add_argument('--sv',type=Path)
    p.add_argument('--manifests',type=Path,default=HERE)
    p.add_argument('--previous',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--online',action='store_true')
    p.add_argument('--only',nargs='+')
    main(p.parse_args())

