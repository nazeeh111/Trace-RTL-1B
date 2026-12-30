# Frozen carry constructors

[portable_writer.py](portable_writer.py) accepts a complete table of one-bit processor rules and a word width. It builds candidate graphs, records the orders and can check every output over the complete input space. It has no interface to implementation scores. The constructor opens only its own model bundle and the local technology library.

The supported widths are 12, 16, 24 and 32. A rule is the same `Rule` object used by the public synthetic generator. Pass one rule per opcode, including all aliases. The number of opcodes must be a power of two. The caller supplies an existing mode table. It need not appear in the synthetic bank.

## Python

Run in a fresh Python process from the repository root with the pinned CPU environment and native dependencies built as described in [PROTOCOL.md](PROTOCOL.md).

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("studies/intervals").resolve()))
from portable_writer import Constructor

engine = Constructor("/path/to/writer-delayed")
result = engine.propose(values, width, assigned=0)
tickets = result.plan["offers"]["delayed"]
graphs = result.circuits("delayed")
rtl = result.verilog("delayed")
```

Each arm supplies one to three ordered graphs. `graphs` contains the in-memory AIGs and `rtl` contains complete Verilog byte strings in the same order. Graph digests are SHA-256 over each graph's binary representation. `result.plan["seal"]` commits the ordered offers from every arm. `result.charges` contains setup, proposal and BDD verification CPU. Keeping the engine alive between inputs avoids repeating the load. The constructor counts model loading after imports, graph reconstruction and the work of all arms against the same 180 CPU-second limit.

The optional `assigned` argument chooses a reference encoding from 0, 1 or 2. Without that argument, the constructor uses the deterministic assignment from the training protocol. Use one assignment for every arm of a donor.

For the delayed constructor, pass an SQLite connection as `first_db` together with a stable integer `index` to persist the first decisions before rendering final AIGs. Use a dedicated database per trial. The constructor uses an in-memory SQLite connection when none is supplied.

## Comparisons

| Bundle | Main arm | Matched controls | Other useful references |
|---|---|---|---|
| Delayed | `delayed` | `myopic`, `shuffle`, `cold`, `direct`, `means`, `structural`, `price` | `standard`, `dynamic`, `lines`, `roots` |
| Delayed, assigned encoding only | `fixed_delayed` | `fixed_myopic` | `standard`, `dynamic` |
| Grouped | `actor` | `mirror`, `neutral`, `shuffled`, `analytic`, `separate`, `trace` | `structural`, `templates`, `grid`, `catalogue`, `standard`, `linear_roots` |
| Grouped, complementary proposals | `portfolio_set` | `portfolio_individual`, `portfolio_unary`, `portfolio_shuffle`, `portfolio_global`, `portfolio_width`, `portfolio_price` | Same as grouped |

For `delayed` and its matched controls, ticket one is the terminal circuit, ticket two is the graph after the first move and ticket three is the isolated complementary edit. Use the matching encoding within `roots` for the separate four-graph mechanism check. For `play_delayed` and `play_myopic`, exactly one ticket implements play with stopping available. These comparisons are distinct. Do not pool offers from different arms.

For the architecture search and the complementary set policy, all three tickets are operating proposals. The set policy and its matched controls share the same shortlist. Each arm is scored against the same independent reference.

## Rebuilding a bundle

After the fitting stages, run the packer on the work directory. It copies the signed inference files and fixed empirical orders. Each bundle has a `writer.json` manifest with file names, byte counts and digests. The grouped bundle also needs the fitted actor from `fixed-fit`. The delayed bundle needs the joint grouped price model from `block-fit`.

```bash
d=studies/intervals
q=/path/to/work/carry69
python3 "$d/portable_writer.py" pack "$q" "$q/writer-grouped" --kind grouped
python3 "$d/portable_writer.py" pack "$q" "$q/writer-delayed" --kind delayed
python3 "$d/portable_writer.py" example "$q/writer-delayed" studies/microcode/banks52.json.gz \
    --index 3201 --arm delayed --emit "$q/example"
```

The demonstration reads only a public training example. The emitted receipt contains the parent digest, arm, ordered programs, model hashes and Verilog digests. Reusing a fresh process with the same bundle and input should reproduce the proposal seal in the pinned environment.

## Frozen source and weight list

The files `allow-grouped.json` and `allow-delayed.json` list the local source closure and checkpoint artifacts for each writer by repository-relative path, byte count and SHA-256. They cover the callable backend and its controls. They exclude the training labels, generated outputs, optimizer state, reports and examples. The original repository dependency stack and technology files must already be present. Run the check without opening a benchmark or loading PyTorch.

```bash
python3 studies/intervals/inference_allowlist.py grouped --check studies/intervals/allow-grouped.json
python3 studies/intervals/inference_allowlist.py delayed --check studies/intervals/allow-delayed.json
```

The optional runtime trace takes the public synthetic bank as an argument and exercises the actual inference path on training row 3201. It fails if the callable backend reads an undeclared file inside the intervals study. The output additionally inventories files observed elsewhere in the existing checkout, including native dependencies whose hashes may vary by build.

```bash
python3 studies/intervals/inference_allowlist.py grouped \
    --runtime studies/microcode/banks52.json.gz --out /path/to/work/grouped-runtime.json
```
