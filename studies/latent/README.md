# An ALU can need the carry even when nobody reads the sum

On the 32-bit Amber A23 ALU, treating the data bus as the entire specification can silently drop work. Two scalar flags can still depend on an arithmetic operation when the visible bus returns something else. The [constructor](joint_flags.py) infers the missing state transition from the whole truth function of the outputs.

[Inspect both layout repeats](results/layout) · [Check the observations](check_layouts.py) · [Rebuild the experiments](reproduce.sh)

## Changing the meaning of a wire

A section of an adder can force the next carry low, copy it or force it high. Two wires can encode four values. What should the spare code mean?

| Encoding of (x, y) | 00 | 10 | 01 | 11 | Single-bit output given carry `c` |
|---|---|---|---|---|---|
| Select | 0 | c | 1 | c | `x ? c : y` |
| Generate | 0 | c | 1 | 1 | `y OR (x AND c)` |
| Suppress | 0 | 0 | c | 1 | `y AND (x OR c)` |

Each convention gives a different inverse problem for the gating logic. In the last row a low `y` makes `x` irrelevant to the carry. That freedom can let the same intermediate signal serve the output bus. The compiler still checks the next state and visible result for every instruction and input pair. [The algebra](algebra.py) includes three more conventions and a small exhaustive check that the six cover all 36 surjective assignments under signed wire permutations. The two CPU screens tried the three listed here alongside static and catalogue construction.

For each of Amber's 512 control settings, [the flag analysis](joint_flags.py) computes the residual scalar outputs with any extra controls enumerated. It tries the terminal carry, its predecessor, their difference, constants and inversions. Exactly one compatible recurrence survived per setting in this example. The phase of the internal carry can vary with the opcode. Both the initial state and the taps must account for it. No restriction is placed on input combinations.

## What reached routing

Two **previously examined** processor blocks, chosen for mechanism development. These are classical, postselected controls for future learning experiments. The independent study's [original outcomes](../independent/RESULTS.md) stand.

| Design and implementation | Mapped area | Setup slack | Routed cell area | Extracted setup slack |
|---|---:|---:|---:|---:|
| Amber, original | 641.858 | +0.215737 | 867.692 | +0.173216 |
| Amber, static | 587.594 | +0.710515 | 792.680 | +0.611577 |
| Amber, suppress | 530.670 | +0.168398 | **771.666** | +0.172602 |
| RVX, original | 1326.542 | **−0.139323** | 1764.910 | +0.166476 |
| RVX, static | 889.238 | +0.717064 | 1110.018 | +0.754950 |

Area in µm², slack in ns. Every routed row uses the same virtual 2 ns clock, Nangate45 cells, 0.1 ns input and output delays, 0.05 ns input transition and a 5 fF output load. Each pair shares a floorplan, 68 µm per side on Amber and 74 µm on RVX. Both sides receive placement repair, routing, RC extraction, timing analysis and a netlist equivalence check. The area measure sums cell areas. Die outlines are fixed. These are OpenROAD runs on a research platform. No silicon, power, hold or foundry signoff claim is made.

* **Amber** saved 11.07% routed cell area versus the original under the default ABC flow. The static construction saved 8.65% and had more margin. Ten preliminary candidates were screened. The two routed candidates used Brent–Kung grouping. The same suppress candidate initially missed timing after placement (−0.267501 ns), then passed after repair (+0.174050 ns) and again with extracted parasitics. Stopping at unrepaired placement would have discarded it.
* **RVX** is a timing rescue only. Keep the original under the strict release rule because the baseline missed mapped timing. Twenty proposals covered sixteen distinct graphs. The original AIG export failed, so a separate readback proof was required. The [recovery](replay_defined.py) rechecks defined outputs and the exact binary graph against the canonical source before repeating the audit. The [standard failure](results/layout/rvx56route), [failed readback](results/layout/rvx56defined) and [incomplete layout export](results/layout/rvx56export) are retained. The corrected experiment reproduces the standard failure and the recovery. It does not reintroduce the two intermediate bugs.

The [screens](results/layout) include all proposals, including alternatives that were never routed. Screens use internal decision diagrams and mapped timing. The three routed candidates additionally require source SAT, EQY, defined outputs, simulation, mapped equivalence, extracted setup, route and electrical checks. Both repeats agree. Amber used 4,096 simulation vectors per candidate and RVX used 4,328. Summing CPU seconds across both repeats, proof and mapping took 54.3, 53.7 and 106.8 seconds for the respective static, suppress and recovered trials. Paired physical work took 539.8, 593.8 and 937.0 seconds. The screens themselves took 61.1 and 126.5 CPU seconds. No GPU was used.

## Reproduce locally

The [toolchain](../../forge/README.md) fixes the library and implementation assets. Follow [input reconstruction](../independent/README.md#reconstruct-the-held-out-inputs) through `enroll.py`, keeping processor files in private scratch space. Set `b` to that reconstructed directory, `platform` to the pinned routing files and `work` to a fresh scratch directory. Run from the repository root.

```sh
python3 studies/latent/check_layouts.py
python3 studies/latent/test_receipts.py
bash studies/latent/reproduce.sh "$b" "$platform" "$work"
```

The first command audits records only. The second checks rejection of altered records. The shell script checks the input hashes, rebuilds the programs, repeats implementation, then compares the measurements, netlist identities, layout and extracted wiring with the release. Use a fresh directory to force a new run. Reusing a directory resumes interrupted work. Only a full fresh replication independently reruns the proofs. No upstream source or derived processor RTL is bundled.

To check all the two-wire composition laws after building the libraries, run

```sh
PYTHONPATH="studies/latent:$PYTHONPATH" python3 -c 'import algebra; print(algebra.laws())'
```
