"""Use a frozen carry writer on a directly supplied mode table.

This API takes complete Rule objects and a width. It never opens a
benchmark, training database, synthesis result or timing report. The
optional demonstration command loads a public training example.
"""
from pathlib import Path
from dataclasses import dataclass
import argparse
import json
import sqlite3
import hashlib


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(ok,note):
    if not ok:
        raise ValueError(note)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def modules(kind):
    if kind=='delayed':
        import journey_trial as runner
    else:
        check(kind=='grouped','unknown writer')
        import block_trial as runner
    return runner


def ingredients(kind):
    if kind=='delayed':
        return [*('bellman-'+n for n in ('second','delayed','myopic','shuffle','direct')),
                'block-joint'],['bellman-delayed/initial.safetensors','bellman-means.json']
    check(kind=='grouped','writer kind')
    return [*('block-'+n for n in ('joint','shuffle','separate','trace')),
            *('portfolio-'+n for n in ('set','shuffle','individual','unary')),
            'actor'],['portfolio-means.json']


def pack(folder,out,kind):
    """Copy signed tensors and the fixed order tables, never optimizer state."""
    stages,extras = ingredients(kind)
    out.mkdir(parents=True,exist_ok=True)
    def write(name,data):
        dest = out/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix(dest.suffix+'.tmp')
        tmp.write_bytes(data)
        tmp.replace(dest)
        return dict(sha256=digest(data),bytes=len(data))
    metrics = json.loads((folder/'block-joint/metrics.json').read_bytes())
    bank = metrics['config']['panel']['config']['data']
    files = {}
    for tag in stages:
        data = json.loads((folder/tag/'metrics.json').read_bytes())
        require_finished = len(data['history'])==data['config']['epochs']
        check(require_finished and data['config']['panel']['parents']==256,'unfinished weights')
    for name in [*(k+'/int8.safetensors' for k in stages),*extras]:
        files[name] = write(name,(folder/name).read_bytes())
    meta = dict(format=1,kind=kind,training_digest=bank,files=files,
                widths=[12,16,24,32],cap=3,proposal_seconds=180)
    record = write('writer.json',canonical(meta)+b'\n')
    print(kind,'manifest',record['sha256'],'artifacts',len(files),'bytes',
          sum(v['bytes'] for v in files.values()),flush=True)
    return meta


def verify(folder):
    meta = json.loads((folder/'writer.json').read_bytes())
    stages,extras = ingredients(meta['kind'])
    permitted = {*(k+'/int8.safetensors' for k in stages),*extras}
    check(meta['format']==1 and set(meta['files'])==permitted and meta['cap']==3 and
          meta['widths']==[12,16,24,32] and meta['proposal_seconds']==180,'manifest')
    for name,record in meta['files'].items():
        data = (folder/name).read_bytes()
        check(record==dict(sha256=digest(data),bytes=len(data)),'changed checkpoint '+name)
    return meta


@dataclass
class Result:
    plan: dict
    graphs: dict
    charges: dict

    def circuits(self,arm):
        return [self.graphs[v['graph']] for v in self.plan['offers'][arm]]

    def verilog(self,arm):
        from collect_spans import lab
        return [lab.verilog(g) for g in self.circuits(arm)]


class Constructor:
    def __init__(self,folder,lib=None):
        from collect_spans import cpu, library, torch
        start = cpu()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.folder = Path(folder)
        self.meta = verify(self.folder)
        self.kind = self.meta['kind']
        self.runner = modules(self.kind)
        self.lib = library() if lib is None else lib
        *self.players,self.weights = self.runner.models(self.folder,self.meta['training_digest'])
        self.setup = cpu()-start

    def propose(self,values,width,assigned=None,proof=True,first_db=None,index=0):
        """Select all programs without mapper feedback and return their graphs.

        Use explicit assigned=0, 1 or 2 for a caller-designated encoding.
        By default the same deterministic assignment as training is used.
        For durable early commitments pass an SQLite connection dedicated
        to this trial and a stable per-parent integer index.
        """
        from collect_spans import cell, cpu, random, raw, sha, validate
        from workloads import vars_
        from collect_blocks import choices
        t = cpu()
        values = tuple(values)
        n = len(values)
        check(width in self.meta['widths'] and n>=2 and n&(n-1)==0, 'unsupported shape')
        donor = sha(raw([width,n.bit_length()-1,list(map(vars_,values))]))
        row = dict(width=width,digest=donor)
        if assigned is None:
            assigned = random.Random('carry.cell.1/'+donor).randrange(3)
        check(assigned in range(3),'cell encoding')
        if self.kind=='delayed':
            cells = [cell(values,width,self.lib,'free',i)[0] for i in range(3)]
            material = values,cells,assigned
            own = first_db is None
            db = sqlite3.connect(':memory:') if own else first_db
            try:
                with db:
                    db.execute('create table if not exists firsts (idx integer primary key, item blob)')
                plan = self.runner.plan(row,self.lib,*self.players,db,index,supplied=material)
            finally:
                if own:
                    db.close()
        else:
            items = list(choices(values,width,self.lib))
            tags = [address for address,_ in items]
            cells = [body for _,body in items]
            material = values,cells,[tags.index((k,0)) for k in range(3)],assigned
            plan = self.runner.plan(row,self.lib,*self.players,supplied=material)
        _,graphs = self.runner.reconstruct(row,self.lib,plan,supplied=material)
        elapsed = cpu()-t
        check(elapsed+self.setup<self.meta['proposal_seconds'],'proposal CPU budget')
        check(all(1<=len(v)<=3 for v in plan['offers'].values()), 'proposal cap')
        t = cpu()
        nodes = validate(values,width,graphs) if proof else None
        charges = dict(startup=self.setup,proposal=elapsed,verification=cpu()-t,bdd=nodes)
        return Result(plan,graphs,charges)


def example(a):
    from collect_spans import read,restore
    check(3200<=a.index<3456 or 3458<=a.index<3488,'demonstration is training-only')
    row = read(a.book)['parts']['train'][a.index]
    engine = Constructor(a.folder)
    result = engine.propose(restore(row),row['width'])
    plan = result.plan
    check(plan['parent']==row['digest'],'different donor')
    print('writer',engine.kind,'charges',result.charges,'offers',list(plan['offers']),flush=True)
    print('seal',plan['seal'],'graphs',len(result.graphs),flush=True)
    if a.emit is not None:
        if a.arm is None:
            a.arm = 'delayed' if engine.kind=='delayed' else 'actor'
        texts = result.verilog(a.arm)
        a.emit.mkdir(parents=True,exist_ok=True)
        for i,data in enumerate(texts,1):
            (a.emit/('candidate'+str(i)+'.v')).write_bytes(data)
        records = dict(parent=plan['parent'],arm=a.arm,tickets=plan['offers'][a.arm],
                       verilog=[digest(t) for t in texts],weights=engine.weights)
        (a.emit/'receipt.json').write_bytes(canonical(records)+b'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command',required=True)
    q = commands.add_parser('pack')
    q.add_argument('source',type=Path)
    q.add_argument('out',type=Path)
    q.add_argument('--kind',required=True,choices=('grouped','delayed'))
    q = commands.add_parser('example')
    q.add_argument('folder',type=Path)
    q.add_argument('book',type=Path)
    q.add_argument('--index',type=int,default=3201)
    q.add_argument('--emit',type=Path)
    q.add_argument('--arm')
    args = p.parse_args()
    if args.command=='pack':
        pack(args.source,args.out,args.kind)
    else:
        example(args)
