# A shifter that also carries the arithmetic result

A variable shifter needs to replace some of its data with zero or the sign bit. The learned two-output cell can produce that value on every lane during a shift. On another opcode those very wires produce an arithmetic result. Inserting them inside the shift network can remove an output multiplexer bank.

## Where the join can go

Number stages from the output. In a word of width `2^k` the stages rotate by decreasing powers of two. Assign each column a depth. At every stage the columns that have already joined must be invariant under the corresponding rotation. That invariant makes a path from any output to any input cross the join exactly once. With shifts disabled the surviving stages preserve position. With shifts enabled the join either passes live data or supplies the correct fill.

The grammar either places the entire group at its maximal depth or makes independent decisions on even and odd columns. Its size follows `N(0) = 1` and `N(k) = 1 + N(k−1)²`. This gives 458,330 layouts at 32 bits. [The checker](intersections.py) compares the invariant with explicit path walks. [The second checker](operators.py) reconstructs the word recurrence and literal shifts independently as Boolean functions and requires every output to agree. Neither check grants permission to return a rewritten module.

## A timing failure and a recovery

On one synthetic fixture, all 19 first-round variants at 32 bits missed the 2 ns target. They receive zero improvement. After expanding the carry schedules, we used one frozen delay predictor on both cell sources, with up to five proposed cells per demand and three implementation tickets per construction. The two methods shared the same schedule search. They produced 140 and 160 distinct internal graphs, respectively. Below are the smallest feasible mapped areas among the three tickets for each row.

| Construction | Learned writer, µm² | Symbolic retrieval, µm² |
|---|---:|---:|
| Reverse inputs and outputs | 955.472 | 913.710 |
| Separate rotation and result | 918.232 | 887.642 |
| Cell supplies the shift fill | **884.716** | **867.692** |
| Inject fill externally | 958.664 | 929.138 |
| Pass data through cell | 937.916 | 938.980 |

The best learned and retrieved circuits had +0.241 and +0.381 ns slack. The wiring helped both. Retrieval won this example. This is an internal Nangate45 ABC and STA screen with mapped equivalence, without placement or routing. Graph counts differ, so these measurements cannot isolate a model effect at matched CPU time.

[16-bit trial](../foundry/results/log/demo99b.txt) · [32-bit failures](../foundry/results/log/demo99c.txt) · [All 30 timed tickets](../foundry/results/log/timing100A.txt) · [Machine-readable decisions](../foundry/results/junction/front100.json)

Run from the repository root with the synthesis environment and the [cell-writer prerequisites](../foundry/README.md#reproduce).

```bash
python3 studies/junction/intersections.py
r=studies/foundry/results
model="$r/foundry/fit91A/final.int8.safetensors"
lib="$r/relational/rel89dcheck.json.gz"
python3 studies/junction/operators.py "$model" --width 16 --map
python3 studies/junction/operators.py "$model" --width 32 --map
python3 studies/junction/fronts.py "$model" "$lib" "$(mktemp)"
```

The fixture exercises full and half-width shifts, high count bits and sign extension. It also injects a wrong result bit to make sure the proof rejects a mutation. The separate [training collector](lessons_join.py) adds shifts only after the family split, retaining every distinct arithmetic operation. Its [four-group smoke check](../foundry/results/log/collect99z.txt) includes the cost of unsuccessful variants.
