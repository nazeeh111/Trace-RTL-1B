"""Check the twice proved normalized instances and register immutable hashes."""
from register import read,digest,HERE,frozen,require,verify,Path,save
import sys,json

def verify_elaborations(folder,raw):
    config=verify()
    report=read(folder/'elaboration.json')
    require(report['frozen']==config['identity'],'changed commitment')
    tests={r['id']:r for r in read(raw/'cases.json') if r['group']=='RTL-OPT'}
    items=read(folder/'cases.json')
    declared={s['id']:s for s in items}
    require(len(items)==len(declared) and len(tests)==40,'repeated instance')
    known=[]
    for row in report['records']:
        orig=tests.pop(row['id'])
        require(row['sha']==orig['sha256']==digest(raw/orig['file']),'source commitment')
        if not row['eligible']:continue
        name=row['id']+'-default'
        item=declared.pop(name)
        evidence=row['first']
        require(evidence==row['replay'] and evidence['source']==row['sha']
                and evidence['top']==row['top']==orig['top']==item['top'],'source replay')
        require(item['benchmark'] and item['file']==name+'.v' and
                evidence['net']==item['sha256']==digest(folder/item['file']),'elaboration bytes')
        require(evidence['defined'] and evidence['eqy'] and evidence['sat']
                and evidence['simulation']['count']>0,'unproved elaboration')
        key=dict(top=item['top'],sha256=item['sha256'])
        require(key not in known,'duplicate')
        known.append(key)
    require(not tests and not declared,'unaccounted inputs')
    return known,report,items

if __name__=='__main__':
    raw,folder=map(Path,sys.argv[1:])
    hashes,report,items=verify_elaborations(folder,raw)
    canonical=[dict(top=r['top'],sha256=r['sha256']) for r in read(HERE/'cpu-cases.json')]
    registry=frozen/'normalized.json'
    path=HERE/'parameter-cases.json'
    if path.exists():
        # Replay may complete extra instances that originally timed out.
        # Keep the fixed secondary roster and require every locked byte.
        selected=read(path)
        require(all(row in items for row in selected),'incomplete replay')
        expected=canonical+[dict(top=r['top'],sha256=r['sha256']) for r in selected]
        extra=HERE/'independent'/'cases.json'
        if extra.is_file():
            expected+=[dict(top=r['top'],sha256=r['sha256']) for r in read(extra)]
        require(read(registry)==expected,'unexpected registry')
        save(folder/'registered.json',selected)
    else:
        require(read(registry)==canonical,'unexpected registry')
        save(path,items)
        save(HERE/'elaboration.json',report)
        stage=registry.with_suffix('.tmp')
        save(stage,canonical+hashes)
        stage.replace(registry)
        selected=items
        save(folder/'registered.json',selected)
    print('verified',len(selected),'registered instances')
