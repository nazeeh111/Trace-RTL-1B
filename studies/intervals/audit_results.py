"""Replay sealed claims with NumPy or optionally reconstruct every graph."""
from carry_report import (
    Path, argparse, gzip, json, raw, require, sha, substrate,
)


def read(path):
    return json.loads(path.read_bytes())


def verify_weights(directory):
    files = read(directory/'contents.json')
    for name,tag in files.items():
        path = directory/name
        require(path.resolve().is_relative_to(directory.resolve()),'invalid path')
        require(path.stat().st_size==tag['bytes'] and sha(path.read_bytes())==tag['sha256'],
                'changed file '+name)
    for name,v in read(directory/'training.json')['runs'].items():
        b = (directory/'models'/name/'int8.safetensors').read_bytes()
        require(len(b)==v['signed_bytes'] and sha(b)==v['signed_sha256'], 'weights '+name)


def verify(path,book,grouped,proof,replay=0,native=None):
    result = read(path/'results.json')
    archive = (path/'receipts.json.gz').read_bytes()
    require(sha(archive)==result['audit_sha256'],'changed compressed records')
    data = json.loads(gzip.decompress(archive))
    cfg = data['config']
    require(cfg==result['settings'] and cfg['fold']=='train' and cfg['book']==sha(raw(book))
            and cfg['start']==3584 and cfg['end']==3712 and cfg['cap']==3, 'wrong contest')
    require([v['index'] for v in data['records']]==list(range(3584,3712)), 'missing parents')
    if proof or replay:
        from collect_spans import library, torch, validate, lab
        if grouped:
            from block_trial import reconstruct
        else:
            from carry_trial import reconstruct
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        lib = library()
    if replay:
        folder = path.parent/'models'
        if grouped:
            from block_trial import models, plan
            prices,writer,sets,weights = models(folder,cfg['book'])
            invoke = lambda row: plan(row,lib,prices,writer,sets)
        else:
            from carry_trial import Conditioner, models, plan
            specs,weights = models(folder)
            op = Conditioner(native) if native is not None else None
            invoke = lambda row: plan(row,lib,specs,op)
        require(weights==cfg['weights'],'different inference files')
    records = []
    graphs = 0
    for item in data['records']:
        index = item['index']
        row = book['parts']['train'][index]
        require(row['digest']==item['parent'] and row['width']==item['width'] and
                item['nodes']>0 and sha(raw(item['offers']))==item['seal'], 'changed submission')
        if len(records)<replay:
            generated = invoke(row)
            require(generated['seal']==item['seal'], 'policy replay at '+str(index))
        addresses = set()
        for choices in item['offers'].values():
            used = {x['graph'] for x in choices}
            require(1<=len(choices)<=3 and len(choices)==len(used), 'proposal cap')
            addresses.update(used)
        labels = item['metrics']
        emitted = item['rtl']
        rtl = (index-3584)%cfg['rtl_every']==0
        require(set(labels)==addresses and set(emitted)==(addresses if rtl else set()),
                'missing mapping record')
        require(all(m.get('cec') or 'error' in m for m in emitted.values()),'unverified RTL')
        graphs += len(labels)
        if proof:
            values,pool = reconstruct(row,lib,item)
            require(set(pool)==addresses and validate(values,row['width'],pool)>0,'BDD replay')
            for h,m in emitted.items():
                if m.get('cec'):
                    require(sha(lab.verilog(pool[h]))==m['candidate'] and
                            sha(lab.verilog(pool[item['anchor']]))==m['spec'], 'changed RTL')
        submitted = item['offers']
        if grouped:
            submitted = {k:v for k,v in submitted.items() if not k.startswith('bridge')
                         and k not in ('canonical','mechanical','sk_roots')}
        records.append(dict(plan=dict(item,offers=submitted),metrics=labels,rtl=emitted))
    require(sha(raw([v['plan']['seal'] for v in records]))==result['receipts'],'receipt list')
    refs = ('structural','templates','standard','ripple') if grouped else ('standard','dynamic','ripple')
    for kind in ('metrics','rtl'):
        panel = [v for v in records if v[kind]]
        recomputed = substrate(panel,kind,'actor',refs)
        expected = {k:v for k,v in result[kind].items() if k not in ('switches','attribution')}
        require(raw(recomputed)==raw(expected),'different paired scores')
        if grouped:
            from attribution import attribution
            require(raw(attribution(panel,kind))==raw(result[kind]['attribution']),
                    'different attributed uplift')
    if grouped and proof:
        from block_report import switches
        for kind in ('metrics','rtl'):
            panel = [dict(plan=dict(item,diagnostics=item['switches']),metrics=item['metrics'],
                          rtl=item['rtl']) for item in data['records'] if item[kind]]
            require(raw(switches(panel,kind))==raw(result[kind]['switches']),'bridge report')
    print(path.name,len(records),'parents',graphs,'unique within-parent graph records',
          'reconstructed' if proof else 'checked','policies replayed',min(replay,len(records)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--book',type=Path,default=Path('studies/microcode/banks52.json.gz'))
    p.add_argument('--proof',action='store_true')
    p.add_argument('--replay',type=int,default=0,help='replay this many proposals per study')
    p.add_argument('--native',type=Path,help='optional compiled conditioner')
    a = p.parse_args()
    require(0<=a.replay<=128, 'requested replay length')
    verify_weights(a.directory)
    bank = json.loads(gzip.decompress(a.book.read_bytes()))
    for part in ('fixed','grouped'):
        verify(a.directory/part,bank,part=='grouped',a.proof,a.replay,a.native)
