"""One static, technology-independent RTL proposal for a normalized combinational module."""
from pathlib import Path
import argparse
import json
import re
import signal
import subprocess
import sys
import tempfile
import time

from compiler import Compiler
from graph import Graph


RECIPES = {
    1: 'drwsat; dc2; balance; rewrite -z; balance',
    2: '&get -n; &syn2; &put; dc2; balance',
    3: ('drwsat; resub -K 10; resub -K 12 -N 2; balance; '
        'refactor -z; rewrite -z; balance; drwsat'),
}


def run(args, directory, limit):
    if limit < .1:
        raise TimeoutError()
    proc = subprocess.run(args, cwd=directory, timeout=limit, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    if proc.returncode:
        raise ValueError(proc.stdout.decode(errors='replace')[-500:])


def size(graph, top, ports):
    # Unit Boolean costs. A recovered xor or mux is charged twice as
    # much as an AND. Retain a contribution from the raw DAG count.
    code = graph.verilog(top, ports)
    typed = code.count('wire ') + code.count(' ? ') + code.count(' ^ ')
    nodes, depth = graph.score()
    return nodes, typed, depth


def score(stats):
    nodes, typed, depth = stats
    return (nodes + 2*typed) * (1 + max(depth - 32, 0) / 80)


def propose(src, top, mode=1, debug=False):
    start = time.monotonic()
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_$]*', top) or len(src) > 1000000:
        return src
    with tempfile.TemporaryDirectory(dir='.') as td:
        d = Path(td)
        (d / 'source.v').write_bytes(src)
        command = (f'read_verilog source.v; hierarchy -top {top}; proc; flatten; '
                   'opt; check -assert; write_json net.json')
        run(['yosys', '-q', '-p', command], d, 5)
        module = json.loads((d / 'net.json').read_text())['modules'][top]
        comp = Compiler(module, mode)
        g = comp.run()
        if not 0 < g.score()[0] <= 30000:
            return src
        (d / 'org.aig').write_bytes(g.binary())
        original = size(g, top, comp.ports)
        choices = [(original, g)] if mode == 1 else []
        for k in ([1, 2, 3] if mode == 1 else [mode]):
            cmd = f'read_aiger org.aig; {RECIPES[k]}; strash; write_aiger -s result{k}.aig'
            run(['yosys-abc', '-c', cmd], d, min(5, 23-(time.monotonic()-start)))
            h = Graph.load((d / f'result{k}.aig').read_bytes(), g.n, len(g.out))
            choices.append((size(h, top, comp.ports), h))
        metric, selected = min(choices, key=lambda pair: score(pair[0]))
        if debug:
            print([s for s, _ in choices], metric, len(comp.override), file=sys.stderr)
        # When purely Boolean lowering has little evidence of a smaller
        # network, leave the input untouched for the standard optimizer.
        arithmetic = {'add', 'neg', 'sub', 'le', 'lt', 'ge', 'gt', 'mul'}
        if (mode == 1 and not comp.override and not arithmetic.intersection(comp.kind.values())
                and (metric[0] > .92*original[0] or metric[1] > .92*original[1])):
            return src
        return selected.verilog(top, comp.ports, mode != 3).encode()


def timeout(*_):
    raise TimeoutError('proposal budget exhausted')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', type=Path)
    ap.add_argument('top')
    ap.add_argument('output', type=Path)
    ap.add_argument('--variant', choices=[1, 2, 3], type=int, default=1)
    ap.add_argument('--debug', action='store_true')
    args = ap.parse_args()
    src = args.input.read_bytes()
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 25)
    try:
        ret = propose(src, args.top, args.variant, args.debug)
    except Exception:
        if args.debug:
            raise
        ret = src
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    args.output.write_bytes(ret)


if __name__ == '__main__':
    main()
