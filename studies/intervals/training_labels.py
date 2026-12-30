"""Pack only measured training labels and regenerate their exact inputs.

Rebuilding a panel calls no implementation or timing tool. It regenerates
every candidate directly from the public synthetic training bank, checks
the graph and parent digests, and can replay full BDD equivalence.
The fitted model's training-panel digest must match after regeneration.
"""
from carry_report import Path, argparse, gzip, json, raw, require, sha
from carry_training import readrows
import sqlite3
import zlib


def shape(part,item):
    keys = dict(cohort=('anchor','cell','outputs'),blocks=('cells',),journeys=('view',))[part]
    return sha(raw({k:item[k] for k in keys}))


def package(work,part):
    src = work/(part+'.sqlite')
    db = sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True)
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    db.close()
    records = []
    for idx,item in readrows(src):
        require(idx==3200+len(records) and item['symbolic']>0,'parent order')
        record = dict(index=idx,parent=item['parent'],seal=shape(part,item),
                      metrics=item['metrics'],symbolic=item['symbolic'])
        if part=='cohort':
            record['rtl'] = {h:{k:t for k,t in v.items() if not k.endswith('cpu')}
                             for h,v in item['rtl'].items()}
        records.append(record)
    require(len(records)==256 and len({v['parent'] for v in records})==256, 'incomplete panel')
    return dict(part=part,header=cfg,records=records)


def fixed(row,lib,cfg):
    from carry_trial import prepare, rebuild, trace
    from collect_spans import samples, code, stamp
    require(cfg['code']==code() and cfg['protocol']==stamp(), 'different fixed instrument')
    w = row['width']
    values,b,body = prepare(row,lib)
    outputs = {}
    pool = {}
    for key,entry in samples(row,cfg['limit']).items():
        g = b.graph(w,rebuild(w,entry))
        h = sha(g.binary())
        pool[h] = g
        outputs[key] = dict(tree=entry,graph=h,score=g.score())
    return dict(outputs=outputs,anchor=trace(b,w),cell=body),values,pool


def grouped(row,lib,cfg):
    from collect_blocks import (
        anchor_record, canonical, choices, classical, code, four, random,
        restore, sample, stamp,
    )
    require(cfg['engine']==code() and cfg['technology']==stamp(),'different group instrument')
    w = row['width']
    n = w-1
    assigned = random.Random('carry.cell.1/'+row['digest']).randrange(3)
    rng = random.Random('carry.release.1/'+row['digest'])
    values = restore(row)
    cells = []
    pool = {}
    for (enc,ordinal),b in choices(values,w,lib):
        rec = anchor_record(b,w)
        trees = dict(line=classical(n,'linear'),root=classical(n,'sk'),offset=sample(n,rng))
        if ordinal==0 and enc==assigned:
            trees.update(four(n,canonical(n)),brent=classical(n,'bk'))
        plans = {}
        for name,t in trees.items():
            g = b.graph(w,t)
            h = sha(g.binary())
            pool[h] = g
            plans[name] = dict(jump=t.jump,graph=h,score=g.score(),**t.description())
        cells.append(dict(rec,encoding=enc,ordinal=ordinal,plans=plans))
    return dict(width=w,cells=cells,seal=sha(raw(cells))),values,pool


def delayed(row,lib,cfg):
    from collect_journeys import code, describe, material, stamp
    require(cfg['engine']==code() and cfg['technology']==stamp(),'different return instrument')
    values,bodies,assigned = material(row,lib)
    view,pool = describe(row['width'],bodies,assigned)
    return dict(view=view,seal=sha(raw(view))),values,pool


def reload_panel(work,panel,bank,proof=False):
    from collect_spans import db_open, library, torch, validate
    torch.set_num_threads(1)
    lib = library()
    cfg = panel['header']
    part = panel['part']
    fn = dict(cohort=fixed,blocks=grouped,journeys=delayed)[part]
    require(cfg['start']==3200 and cfg['end']==3456 and len(panel['records'])==256
            and cfg.get('part',cfg.get('fold'))=='train'
            and cfg.get('data',cfg.get('dataset'))==sha(raw(bank)), 'different training data')
    work.mkdir(parents=True,exist_ok=True)
    path = work/(part+'.sqlite')
    require(not path.exists(), 'use an empty output directory')
    db = db_open(path,cfg)
    for idx,record in enumerate(panel['records'],3200):
        donor = bank['parts']['train'][idx]
        key = donor['digest'],'train',idx
        require(idx==record['index'] and key[0]==record['parent'], 'different donor')
        item,values,pool = fn(donor,lib,cfg)
        require(shape(part,item)==record['seal'] and set(pool)==set(record['metrics']),
                'different proposal panel')
        if proof:
            require(validate(values,donor['width'],pool)>0, 'BDD replay')
        for key_ in ('index','parent','metrics','symbolic','rtl'):
            if key_ in record:
                item[key_] = record[key_]
        with db:
            db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(item),6)))
        if (idx-3199)%16==0:
            print(part,'restored',idx-3199,flush=True)
    db.close()


def compare(work,part,training):
    from types import SimpleNamespace
    args = SimpleNamespace(data=work/(part+'.sqlite'),n=256,partial=False,loss='joint')
    rows = training['runs']
    if part=='cohort':
        from fit_spans import dataset
        checks = {'joint':dataset(args)[-1]}
    elif part=='blocks':
        from fit_blocks import dataset
        from fit_portfolio import data
        checks = {'block-joint':dataset(args)[-1],'portfolio-set':data(args.data,256)[-1]}
    else:
        from fit_bellman import data
        checks = {'bellman-delayed':data(args.data,256)[-1]}
    for name,panel in checks.items():
        require(raw(panel)==raw(rows[name]['config']['panel']), 'changed training panel '+name)
        print('verified',name,panel.get('seal',panel.get('panel')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path,help='portable result directory')
    p.add_argument('work',type=Path,help='new work directory')
    p.add_argument('--book',type=Path,default=Path('studies/microcode/banks52.json.gz'))
    p.add_argument('--proof',action='store_true')
    a = p.parse_args()
    metadata = json.loads((a.directory/'contents.json').read_bytes())
    training = json.loads((a.directory/'training.json').read_bytes())
    bank = json.loads(gzip.decompress(a.book.read_bytes()))
    available = [k for k in metadata if k.startswith('labels/') and k.endswith('.json.gz')]
    require(available, 'no measurement packs')
    for name in sorted(available):
        source = a.directory/name
        require(source.resolve().is_relative_to(a.directory.resolve()),'invalid label path')
        payload = source.read_bytes()
        require(sha(payload)==metadata[name]['sha256'], 'changed label pack')
        panel = json.loads(gzip.decompress(payload))
        dest = a.work/'carry69'
        reload_panel(dest,panel,bank,a.proof)
        compare(dest,panel['part'],training)
