# Choosing one cell encoding for ripple

Learning can enter a carry circuit by choosing the encoding of its
cells or by routing carry dependencies. This [exploratory
comparison](ENCODING_PLAN.md) fixes every carry predecessor to its
immediate neighbor. Each selector receives exactly the same three
ripple implementations, one per encoding. It picks one complete
datapath before implementation. None of the algorithms in this
comparison generate a new carry topology.

## Training and controls

The [constructor](encoding_writer.py) builds the three graphs from
the raw mode table. It estimates full area and delay in three ways.

* **Structural** estimates use the gate count and depth of each AIG.
* **Hand prices** use the analytic carry recurrence.
* **Neural prices** use the original frozen grouped price network
  on the same circuits.

The [selector](encoding_choice.py) fits a small linear cost model.
It uses only the 204 designated fitting parents from the public
synthetic bank. Each contributes three measured training graphs.
The model has a width-by-encoding intercept and four features per
price source. The combined fit uses all three sources and has 24
coefficients. The classical fit uses the first two and has 20
coefficients. Each uses the same fitting costs, centering, scaling
and ridge penalty. The classical fit is itself trained on measured
data. This comparison tests the extra information from the neural
price estimates.

For each fitting parent the best on-time ripple area B sets the scale.
An on-time graph with area A receives a cost of min(1, A/B − 1).
A miss or failure receives cost 1, equivalent to doubling the area.
When no graph is on time, all costs are zero. These costs define an
explicit tradeoff for learning. The analysis reports the underlying
timing and area separately. Centering across the three candidates
eliminates any common parent-specific offset. The implementation
checks the regularized normal equations after fitting.

One empirical control chooses the constant encoding by training
cost at each width. Another fixes the same encoding for all widths.
The recorded controls also include each constant, the assigned
encoding, and the original price rules alone. Each uses one graph.
An oracle over all three is a diagnostic with greater information.

## Verification and interpretation

The [analysis](encoding_results.py) checks every price record and
choice against the frozen model and recomputes both fits. Then it
matches all three complete AIG identities to each parent's original
measurements. The 96 unrestricted, 128 grouped and 88 delayed
development parents are disjoint. The 312-parent aggregate compares
only rules applied to these same ripple candidates and the conventional
reference. Separate comparisons with the original first submissions
from each study never combine generation methods across cohorts.
The emitted-Verilog flow uses the original evaluation subsets. Each
instrument has its own costs and oracle.

The cost difference is control cost minus combined-model cost in
percentage points. Direct signed area differences in library units
or percentages retain losses. A comparison missing either on-time
graph contributes zero area. Every parent remains in the denominator.
Timing and failures are counted separately. The descriptive 95%
intervals use 4,096 paired parent resamples. There is no correction
for multiple comparisons. Results for the original unrestricted and
delayed methods were already known when the design was chosen.

## Calling the selector

Supply a complete table of `Rule` objects as in the [constructor
instructions](INFERENCE.md). The API opens the two fitted linear
models, the frozen grouped checkpoint bundle and the technology
library. It does not open a training panel or implementation receipts.
BDD verification is on by default.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("studies/intervals").resolve()))
from encoding_writer import Constructor

selector = Constructor()
result = selector.propose(values, width)
graph, = result.circuits("combined")
rtl, = result.verilog("combined")
print(result.plan["choices"], result.charges)
```

## Reproduction

The first two commands use Python and NumPy. Run from the repository
root. The second repeats the fits from the stored features and the
original grouped labels, then verifies choices and measured results.

```bash
d=studies/intervals
python3 "$d/encoding_choice.py"
python3 "$d/encoding_results.py" "$d/encoding"
```

For full graph reconstruction use the [pinned environment](PROTOCOL.md)
after the shared builds. The first command repeats all BDD checks and
requires the same model and proposal identities. The remaining commands
perform a new fit and make all choices in an empty directory. They
reuse the original measurement receipts only after the choices are
saved.

```bash
python3 -u "$d/encoding_writer.py" "$d/encoding" --replay
where=/path/to/new/encoding
python3 -u "$d/encoding_writer.py" "$where"
python3 "$d/encoding_results.py" "$where" --write
```
