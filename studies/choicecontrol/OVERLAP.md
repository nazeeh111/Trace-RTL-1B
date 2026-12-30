# Checking for previously seen controllers

[overlap.py](overlap.py) builds the exact set of functional equivalence
classes of the 1,212 enrolled synthetic controllers. It uses the original
[partition lock](results/lock.json). Every proved variant of an enrolled
controller implements the same table. The lookup therefore covers the
observable functions of those programs, including the reference circuits,
training interventions and submitted alternatives.

This is a finite set. Other draws from a generator, unobserved internal
wires, input restrictions, tied pins and equivalent behavior on a partial
domain are outside the claim. A match of one output can arise from a
common elementary function. It is a diagnostic separate from matching
the whole controller.

## What is frozen

| Key | Comparison |
|---|---|
| `ordered` | Exact input count, pin order, output order, multiplicities and truth words |
| `npn` | Any shared signed permutation of all input pins, any output permutation, independent output complements |
| `reduced` | The same whole-table comparison after discarding constants, signed literals, repeated outputs up to complement and unused inputs |
| `columns` | Separate signed-permutation class of each nontrivial output on its own active pins |

For each family, partition and union, the [aggregate manifest](results/overlap.json)
records counts and hashes of the sorted distinct class keys. It also
commits to the full lookup through one digest. The individual keys are
local lookup data. The manifest contains neither identifiers for an
external panel nor individual function hashes.

| Partition | Enrolled parents | Whole signed classes | Single-output classes |
|---|---:|---:|---:|
| Fit | 960 | 960 | 3,282 |
| Development | 60 | 60 | 247 |
| Transfer | 192 | 192 | 658 |
| Union | 1,212 | 1,212 | 4,009 |

The [transfer sensitivity check](sensitivity.py) verifies whole-table
separation and reports how many visible outputs recur under this exact
relation. It also compares savings on the subset where no single output
matches one from fitting or development. The subset is exploratory.

## Prepare before acquiring inputs

The precomputation needs CPython 3.12, `overlap.py`, `domain.py`,
`results/lock.json`, `forge/agent/graph.py` and
`forge/relation/specification.py` in the checkout layout. No network,
learned weights or technology tools participate.

```sh
set -eu
r=studies/choicecontrol
scratch=$(mktemp -d)
python3 -S "$r/overlap.py" --check "$r/results/overlap.json" \
  --private "$scratch/index.json" > "$scratch/aggregate.json"
cmp "$r/results/overlap.json" "$scratch/aggregate.json"
python3 -S "$r/test_overlap.py"
```

The cache is optional and the destination must be new. Keep it private.
A fresh process can also construct the same lookup directly.

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("studies/choicecontrol").resolve()))
import overlap

index = overlap.build_index()
closure = overlap.manifest(index)
# Or use overlap.load_index(cache_path, closure) with the frozen manifest.
hit = overlap.check(graph, index)
```

Matching with an existing index only needs `overlap.py` and a graph
object with the [repository convention](../../forge/agent/graph.py).
Inputs are limited to 2–8 pins and 1–16 output columns. The graph is
evaluated independently on every assignment. `check` returns the
whole-controller flag `whole`, a separate `any_column` flag, the number of
nontrivial output columns, and the four counts in `counts` and separately
in `splits` for `fit`, `dev` and `test`.

Each whole-controller count is zero or one. A repeated nontrivial output
counts once per position for the column diagnostic. A query column may
match several partitions, so summing per-partition hits can double count.
The global total includes a matching column once per position. The
`whole` flag uses the reduced comparison, which also subsumes stricter
matches because every synthetic parent is already reduced. For external
reports, aggregate counts over cases and publish only aggregate hashes.
The internal `fingerprint` function and cache are unsuitable for release.

## Why the comparison is exact

Negative input phases, pin permutation and negative output phase are
commonly abbreviated NPN. Multiple outputs here must share a single
input transformation. Independent output matches cannot establish a
whole match.

At the next unassigned input position, try every remaining pin in both
phases. Group truth rows by their fixed prefix. For each output count
ones in each group and take the lexicographically smaller vector between
that count vector and its complement. Sort the resulting vectors. This
profile is invariant under changes to the remaining pins and all allowed
output relabelings. Only branches with the least profile are needed,
and **all ties are explored**. Equal transformed tables can be merged
immediately. Recursing gives the same final representative from every
member of the orbit. Conversely, every representative is a transformed
version of its input, so two distinct orbits cannot share it.

Equality is exact before hashing. The compact lookup assumes SHA-256
digest equality for the canonical records. The [tests](test_overlap.py)
compare the partition against direct enumeration for all single-output
three-input functions and all two-output two-input functions. They also
exercise arbitrary signed transformations up to eight inputs, symmetry,
simultaneous versus independent output permutations, padded interfaces
and a generated controller from every family.
