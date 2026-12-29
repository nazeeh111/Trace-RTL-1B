"""Run a local strict audit with an additional binary proposal conversion.

This is an exploratory optimizer. It is outside both the registered
comparison and the later AIGER sensitivity analysis. An internal X never
authorizes a choice of external behavior. The accepted source contract,
all eight original mappings, and physical acceptance checks are retained.
"""
from pathlib import Path
import threading
import json
import argparse
from unittest.mock import patch
from contextlib import contextmanager

import trace_local
from methods import check,digest,composition,ATTEMPTS
import aiger_adapter
import lowered
from circuit_bus import CONTRACT

rtl=composition.rtl
inspect_source=rtl.inspect_source
generate=rtl.generate


def identity():
    return digest(json.dumps([digest(Path(__file__).read_bytes()),aiger_adapter.signature(),
                              lowered.version()],separators=(',',':')).encode())


@contextmanager
def environment():
    """Expand only the proposal graph of an already verified registered shell."""
    note={}
    def front(src,top,path,benchmark=False):
        module,registered=inspect_source(src,top,path,benchmark)
        if not registered or not lowered.undefined(module):
            note['mode']='direct'
            return module,registered
        folder=path/'binary'
        folder.mkdir()
        graph,record=lowered.lower(folder,src,top,module)
        check(record['source']==digest(src) and record['sat'] and record['defined']
              and record['top']==top and record['after']==0,'binary conversion failed')
        note.update(mode='proved',conversion=record)
        rtl.write(folder/'checked.json',record)
        return graph,registered

    def run(src,top,d,receipt,*args,**kwargs):
        receipt['exploratory']=dict(version=identity(),aiger=aiger_adapter.signature(),front=note)
        with patch.object(rtl,'inspect_source',front):
            result=generate(src,top,d,receipt,*args,**kwargs)
        if note['mode']=='proved':
            boundary=note['conversion']
            check(receipt['evidence']['check']['spec']==boundary['spec']
                  ==receipt['evidence']['independent']['spec'],'proof spec changed')
        return result
    with aiger_adapter.using(),patch.object(rtl,'generate',run):
        yield


def optimize(source,top,directory,*,contract=None,benchmark=False,platform=None,policy='plan8',
             attempts=ATTEMPTS):
    check(threading.current_thread()==threading.main_thread(),'use a dedicated process')
    with environment():
        return trace_local.optimize(source,top,directory,contract=contract,benchmark=benchmark,
                                    platform=platform,policy=policy,attempts=attempts)


def replay(source,top,previous,directory,*,contract=None,benchmark=False,platform=None):
    check(threading.current_thread()==threading.main_thread(),'use a dedicated process')
    with aiger_adapter.using():
        # No generation, lowering or policy code is required to recheck RTL.
        return trace_local.replay(source,top,previous,directory,contract=contract,benchmark=benchmark,
                                  platform=platform)


if __name__=='__main__':
    # Use the same CLI parser as the registered local optimizer, with
    # only the checker and generator-front context switched.
    with environment():
        trace_local.main()
