"""Reconstruct and qualify the preregistered processor transfer sample.

The inputs are never part of the repository. Use offline mode for
rechecks. The program which registers weights does not read these inputs.
The program which qualifies inputs does not run candidate selection.
"""
from pathlib import Path
import sys
import math
import re
from contextlib import contextmanager
from unittest.mock import patch
import roster
import controller_screen as controllers

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
OLD=STUDY/'holdout'
sys.path.insert(0,str(OLD))
import cohort
from cohort import require,read,raw,sha,save,sys,argparse
PLAN=HERE/'frozen.json'
RECEIPTS=('sources','units','cases','eligibility','exclusions')


def subjects():
    data=roster.verify()
    projects={}
    for x in data:
        name=cohort.checked(x['project'])
        cohort.checked(x['file'])
        require(x['bytes']<=cohort.MAX_AUX,'file limit')
        projects[name]=x['commit']
    return projects


def version():
    source=[Path(__file__),HERE/'controller_screen.py',controllers.CONTROL/'overlap.py',
            controllers.CONTROL/'results/overlap.json',HERE/'roster.py',HERE/'previous.txt',HERE/'subjects.json',
            OLD/'enrollment.json',OLD/'previous.json',OLD/'eligibility.json',OLD/'sources.json']
    return sha(raw([cohort.code(),{p.relative_to(STUDY).as_posix():sha(p.read_bytes()) for p in source}]))


def prior(path):
    require(path.resolve()==(OLD/'previous.json').resolve(),'missing previous records')
    seen=cohort.seen_before(path)
    def note(k,h,ident):seen.setdefault((k,h),ident)
    meta=read(OLD/'enrollment.json')
    for name in ('previous','sources','eligibility','cases','units','exclusions'):
        require(sha((OLD/(name+'.json')).read_bytes())==meta[name],'previous study changed')
    # Include prior exclusions whenever upstream bytes, a translation,
    # an AIG fingerprint or an operator projection was available.
    q=read(OLD/'sources.json')
    for project,r in q.items():
        for file,h in r['files'].items():
            if file.lower().endswith(('.v','.sv','.vh','.svh')):note('raw',h,project)
    for row in read(OLD/'eligibility.json'):
        ident=row['stamp']['id']
        if 'proof' in row:
            p=row['proof']
            note('raw',p['sha256'],ident)
            note('raw',p['translation'],ident)
            for k,h in p['signature'].items():note(k,h,ident)
        for h in row.get('operations',()):note('operation',h,ident)
    return seen


@contextmanager
def bind():
    # Reuse the exact translation, proof and deduplication flow. Only
    # substitute the new roster and the expanded historical inventory.
    rev=version()
    entries=roster.verify()
    previous=prior(OLD/'previous.json')
    with patch.multiple(cohort,ROSTER=entries,ROSTER_SHA=roster.PIN,
            SUBJECTS=HERE/'subjects.json',FULL=tuple(x['id'] for x in entries),
            verify_roster=subjects,code=lambda:rev,seen_before=lambda _:dict(previous)):
        yield rev


def manifests(root):
    origins,config=cohort.configuration(root)
    for rec in cohort.ROSTER:
        key=rec['id']
        entry=config[key]
        data=origins[rec['project']]
        if 'exclude' in entry:continue
        require(data['license'] in roster.NAMES and data['license_file'] in data['files']
            and data['review'] and data['license_file']!=rec['file'],'license receipt')
        require(not any(t in entry for t in ['assume','parameter','macro','reset']),'unsupported configuration')
        require(rec['file'] in data['files'] and all(name in data['files']
            for k in ('support','units') for name in entry.get(k,())),'missing dependency')
    return origins,config


def finish(dest,origins,config,manifests,earlier,index):
    # Stage the first selection in memory. No public or local receipt
    # should ever classify an excluded controller as an accepted subject.
    values={}
    def stage(file,obj):
        if file.parent==dest and file.stem in ('eligibility','cases','costs','exclusions'):
            require(file.name not in values,'repeated selection')
            values[file.name]=obj
        else:save(file,obj)
    with patch.object(cohort,'save',stage):
        cohort.finalize(dest,origins,config,OLD/'previous.json',dest/'screen')
    rows=values['eligibility.json']
    blocked,summary=controllers.screen(dest,earlier,index,rows,cohort.fingerprint)
    for row in rows:
        key=row['stamp']['id']
        if key in blocked and 'reason' not in row:
            row.update(reason='controller overlap',earlier=blocked[key])
    values['cases.json']=[v for v in values['cases.json'] if v['id'] not in blocked]
    values['exclusions.json'].update(selected=len(values['cases.json']),controllers=summary)
    for name,obj in values.items():
        save(dest/name,obj)
        if name!='costs.json' and (manifests/name).is_file():
            require(read(manifests/name)==obj,'published receipt does not reproduce')
    print('after controller checks',len(values['cases.json']),summary,flush=True)


def validate(dest,origins,config,earlier,index):
    from families import profile
    entries=read(dest/'eligibility.json')
    cases=read(dest/'cases.json')
    excluded=read(dest/'exclusions.json')
    costs=read(dest/'costs.json')
    require(excluded['subjects']==len(cohort.ROSTER)==len(entries)==71 and
        len(cases)==excluded['selected'] and excluded['roster']==roster.PIN,'denominator')
    blocked,summary=controllers.screen(dest,earlier,index,entries,cohort.fingerprint)
    require(summary==excluded['controllers'],'different control records')
    expected=[]
    seen=cohort.seen_before(OLD/'previous.json')
    require(excluded['signature']==sha(raw(sorted(seen))) and excluded['earlier']==len(seen),'exposure')
    for r,item,cost in zip(cohort.ROSTER,entries,costs,strict=True):
        key=r['id']
        project=r['project']
        info=origins[project]
        cfg=config[key]
        home=dest/'screen'/key
        record=read(home/'report.json')
        require(record['stamp']==item['stamp']==cohort.request(r,origins,config) and
            key==cost['id'] and all(math.isfinite(v) and v>=0 for k,v in cost.items() if k!='id')
            and all(item[k]==v for k,v in record['result'].items()),'altered qualification')
        if 'boundary' not in item:
            require(item.get('reason') and ('proof' not in item or
                item['reason'].startswith('ordered boundary: ')),'unexplained exclusion')
            continue
        cohort.source_controls(dest/'raw'/project,info,r,cfg)
        p=item['proof']
        src,logs=cohort.evidence(home,item)
        require(item['checks']==logs and p['top']==cfg['top'] and
            cohort.unconditional(home,r,cfg,info)==item['boundary'],'ordered interface mismatch')
        base=info['files'][r['file']]
        tags=profile(src,p['top'])
        require(tags==item['operations'],'operator tagging')
        keys=[('raw',base),('raw',p['translation']),('raw',p['sha256']),*p['signature'].items(),
            *(('operation',s) for s in tags)]
        common={k:seen[k,h] for k,h in keys if (k,h) in seen}
        for k,h in keys:seen.setdefault((k,h),key)
        if common:
            require(item.get('reason')=='overlap' and item['matches']==common,'overlap missing')
            continue
        if key in blocked:
            require(item.get('reason')=='controller overlap' and item['earlier']==blocked[key],
                    'controller overlap missing')
            continue
        file='inputs/'+key+'.v'
        require('reason' not in item and not (dest/file).is_symlink() and
            src==(dest/file).read_bytes(),'source identity')
        expected.append(dict(id=key,group=r['category'],repository=project,
            family=cfg.get('family',project),benchmark=True,file=file,source_sha256=base,
            **{k:p[k] for k in ('top','sha256','input_bits','output_bits','aig_and')}))
        print('checked',key,p['sha256'],flush=True)
    require(cases==expected and len(seen)==excluded['labels'],'enrollment mismatch')
    return cases


def seal(folder,manifests,rev,write):
    body=dict(roster=roster.PIN,plan=sha(PLAN.read_bytes()),frontend=rev)
    for name in RECEIPTS:
        source=(manifests if name in ('sources','units') else folder)/(name+'.json')
        target=HERE/(name+'.json')
        body[name]=sha(source.read_bytes())
        if write:save(target,read(source))
        require(sha(target.read_bytes())==body[name],'different public receipt')
    path=HERE/'enrollment.json'
    if write:save(path,body)
    require(read(path)==body,'different enrollment')
    print('enrollment',sha(path.read_bytes()),flush=True)


def main(a):
    subjects()
    if a.check:
        print(roster.PIN,version(),len(prior(OLD/'previous.json')))
        return
    require(PLAN.is_file() and not PLAN.is_symlink(),'register first')
    require(a.root and not a.root.resolve().is_relative_to(STUDY.parent),'provide external data root')
    if not a.only:require(a.earlier and a.index,'supply earlier panel and controller index')
    d=a.root.resolve()
    d.mkdir(exist_ok=True,parents=True)
    sv=cohort.tools(a.sv)
    with bind() as rev:
        where=a.manifests.resolve()
        origins,config=manifests(where)
        cohort.acquire(d,origins,a.online)
        if a.recheck or a.publish:
            require(not a.only,'full qualification required')
            validate(d,origins,config,a.earlier,a.index)
            return seal(d,where,rev,a.publish)
        cohort.gather(d,sv,origins,config,a.only or [])
        if not a.only:finish(d,origins,config,where,a.earlier,a.index)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?')
    for k in ('sv','earlier','index'):p.add_argument('--'+k,type=Path)
    p.add_argument('--manifests',type=Path,default=HERE)
    p.add_argument('--only',nargs='+')
    for k in ('check','online','recheck','publish'):p.add_argument('--'+k,action='store_true')
    main(p.parse_args())
