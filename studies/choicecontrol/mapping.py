"""Map independent AIGs, check equivalence and time every output at 2 ns."""
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
import zlib
import json
from domain import REPO, HERE, sha, checked, raw, cpu

sys.path.append(str(REPO/'forge/order'))
import map_cost


def signature(parts):
    return sha(b''.join((HERE/x).read_bytes() for x in parts)+
               (REPO/'forge/agent/graph.py').read_bytes()+
               (REPO/'forge/relation/specification.py').read_bytes())


def platform():
    from collect import LIB_HASH
    checked(sha(Path(os.environ['LIB']).read_bytes()) == LIB_HASH, 'liberty digest')
    return dict(library=LIB_HASH, mapper=map_cost.stamp(),
                **{tool:sha(Path(__import__('shutil').which(tool)).read_bytes())
                   for tool in ('yosys-abc','yosys','sta')})


def measured(graphs):
    """Bisect on failures to retain evidence about unconcerned circuits."""
    if not graphs:
        return []
    try:
        records = map_cost.measured(graphs)
        checked(len(records)==len(graphs),'incomplete batch')
    except (ArithmeticError,ValueError,KeyError,IndexError,subprocess.TimeoutExpired,OSError) as ex:
        if len(graphs)>1:
            cut = len(graphs)//2
            return measured(graphs[:cut])+measured(graphs[cut:])
        return [dict(error=type(ex).__name__)]
    return [dict(area=area,slack=slack,net=net,cec=True) for area,slack,net in records]


def packed(obj):
    return zlib.compress(raw(obj),6)


def unpack(blob):
    return json.loads(zlib.decompress(blob))


def database(path,cfg=None):
    if cfg is None:
        return sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    db = sqlite3.connect(path)
    with db:
        db.execute('create table if not exists metadata(cfg blob not null)')
        db.execute('create table if not exists blocks(idx integer primary key, item blob not null)')
        row = db.execute('select cfg from metadata').fetchone()
        if row is None:
            db.execute('insert into metadata values(?)',(raw(cfg),))
        else:
            checked(row[0]==raw(cfg),'resume configuration mismatch')
    return db


def configured(db):
    return json.loads(db.execute('select cfg from metadata').fetchone()[0])
