"""Run a frozen whole-cell writer on one ordered combinational graph."""
from pathlib import Path
import sys,json
from contextlib import redirect_stdout
from handoff import receive
from craft import recover,package,sha,none,check,cpu,STUDY,raw


def generate(data):
    # Import the recovery hierarchy independently from any selection arm.
    site=recover(data)
    if site is None:return none('no complete word')
    # Pin the physical-cost backend before loading its transitive imports.
    # Controller verification has a different module with the same name.
    sys.path.insert(0,str(STUDY/'invent'))
    import native
    check(Path(native.__file__).resolve()==STUDY/'invent/native.py','wrong timing module')
    sys.path.insert(0,str(STUDY/'foundry'))
    from wordcraft import Policy,Author,compose
    file=Path(data['store'])
    check(file.is_file() and not file.is_symlink() and sha(file.read_bytes())==data['weights'],
          'wrong generator')
    policy=Policy(**data['policy'])
    model=Author(file,policy,Path(data['estimate']) if data.get('estimate') else None)
    out=compose(model,site)
    if not out:return none('unsupported word shape')
    return [package(text,trace) for text,trace in out]


def run(data):
    t=cpu()
    items=generate(data)
    elapsed=cpu()-t
    check(1<=len(items)<=3,'proposal budget')
    for item in items:
        item['trace'].setdefault('stats',{}).update(constructor_cpu=elapsed,weight=data['weights'],
                      kind='writer')
    return items


if __name__=='__main__':
    data=receive(json.load(sys.stdin))
    with redirect_stdout(sys.stderr):items=run(data)
    print(raw(items).decode())
