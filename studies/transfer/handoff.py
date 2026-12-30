"""Order-preserving module transport, separate from canonical digesting."""
import json
import hashlib


def boundary(module):
    return hashlib.sha256(json.dumps(list(module['ports'].items()),sort_keys=True,
                        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def serialize(message):
    # Sorting the port names before the tool renders Verilog can silently
    # change the meaning of positional instantiations. Bind the original
    # sequence separately, then check that sequence before rendering.
    data=message.get('data',message)
    module=data.get('module')
    if module is not None:message=dict(message,ordered_ports=boundary(module))
    return json.dumps(message,sort_keys=False,separators=(',',':'),allow_nan=False).encode()


def receive(message):
    data=message.get('data',message)
    module=data.get('module')
    if module is not None and message.get('ordered_ports')!=boundary(module):
        raise ValueError('transport changed the interface')
    return {k:v for k,v in message.items() if k!='ordered_ports'}


if __name__=='__main__':
    top={'ports':{'z':dict(direction='output',bits=[2]),
                  'a':dict(direction='input',bits=[3],offset=1,signed=1)}}
    for val in (dict(module=top),dict(data=dict(module=top)),dict(data=dict(rows=[]))):
        assert receive(json.loads(serialize(val)))==val
        if 'module' not in val.get('data',val):continue
        bad=json.loads(json.dumps(json.loads(serialize(val)),sort_keys=True))
        try:receive(bad)
        except ValueError:continue
        raise AssertionError('unexpected order accepted')
    print('ordered transport verified')
